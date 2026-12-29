"""Базовый эксперимент: 6500 реальных отзывов, без обогащения.

Положить в корень Frameworks_coursework и запустить из Git Bash:
    ./.venv/Scripts/python.exe train_baseline_text.py

Нужны data/final_real_6500.csv и data/external_validation_1300.csv,
а также pandas, numpy, scipy, scikit-learn, matplotlib, joblib.
psutil необязателен: при наличии записывается пик памяти процесса.

Оценка: пять внешних фолдов с группировкой по заведению. Внутри каждого
обучающего фолда отдельная реальная валидация выбирает число эпох; затем
модель заново обучается на всём обучающем фолде. После CV две модели заново
обучаются на всех 6500 и один раз оцениваются на внешних 1300.
"""

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss)
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent
SEED = 42
TASKS = ("rubrics", "rating")


class PeakMemory:
    """Пиковый RSS процесса, если доступен psutil; иначе None."""

    def __init__(self):
        self.peak_mb = None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        try:
            import psutil
        except ImportError:
            return self
        process = psutil.Process(os.getpid())

        def sample():
            while not self._stop.wait(0.05):
                try:
                    value = process.memory_info().rss / 1024**2
                except psutil.Error:
                    break
                self.peak_mb = max(self.peak_mb or 0, value)

        self.peak_mb = process.memory_info().rss / 1024**2
        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def read_reviews(path, expected_size):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    data = pd.read_csv(path, dtype=str).fillna("")
    required = {"source_id", "text", "rubrics", "rating"}
    if not required.issubset(data.columns):
        raise ValueError(f"В {path} нет колонок: {sorted(required - set(data.columns))}")
    if len(data) != expected_size:
        raise ValueError(f"В {path} ожидалось {expected_size} строк, найдено {len(data)}")
    for column in required:
        data[column] = data[column].str.strip()
    if (data["source_id"].eq("").any() or data["source_id"].duplicated().any()
            or data["text"].eq("").any() or data["rubrics"].eq("").any()
            or not data["rating"].isin([str(i) for i in range(1, 6)]).all()):
        raise ValueError(f"Пустые поля, повтор source_id или неверный рейтинг в {path}")
    normalized = data["text"].str.casefold().str.replace(r"\s+", " ", regex=True)
    if normalized.duplicated().any():
        raise ValueError(f"Повторяющиеся тексты в {path}")
    return data


def validate_split(real, external):
    if set(real["source_id"]) & set(external["source_id"]):
        raise ValueError("Внешняя оценка пересекается с обучением по source_id")
    normalize = lambda values: set(values.str.casefold().str.replace(r"\s+", " ", regex=True))
    if normalize(real["text"]) & normalize(external["text"]):
        raise ValueError("Внешняя оценка пересекается с обучением по тексту")
    for task in TASKS:
        if set(real[task]) != set(external[task]):
            raise ValueError(f"Метки {task} в обучении и внешней оценке различаются")
    if not {"name_ru", "address"}.issubset(real.columns):
        raise ValueError("Для разделения по заведению нужны name_ru и address")


def business_groups(real):
    name = real["name_ru"].str.strip().str.casefold()
    address = real["address"].str.strip().str.casefold()
    group = name + "|" + address
    fallback = name.eq("") | address.eq("")
    group.loc[fallback] = "unknown|" + real.loc[fallback, "source_id"]
    return group.to_numpy()


def make_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98,
                           max_features=100_000, sublinear_tf=True,
                           dtype=np.float32)


def make_classifier():
    return SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4,
                         random_state=SEED, learning_rate="optimal")


def scores(y_true, y_pred, classes):
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=classes,
                             average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def fit_epochs(X, y, classes, epochs, validation=None, patience=4, fold=0):
    """Один проход partial_fit за эпоху; val используется только для выбора эпохи."""
    model = make_classifier()
    rng = np.random.default_rng(SEED + fold * 1000)
    best_f1, best_epoch, waits = -1.0, 1, 0
    history = []
    for epoch in range(1, epochs + 1):
        indices = rng.permutation(X.shape[0])
        model.partial_fit(X[indices], y[indices], classes=classes)
        if validation is None:
            continue
        X_val, y_val = validation
        train_pred = model.predict(X)
        val_pred = model.predict(X_val)
        train_scores = scores(y, train_pred, classes)
        val_scores = scores(y_val, val_pred, classes)
        history.append({
            "epoch": epoch,
            "train_loss": log_loss(y, model.predict_proba(X), labels=classes),
            "validation_loss": log_loss(y_val, model.predict_proba(X_val), labels=classes),
            "train_macro_f1": train_scores["macro_f1"],
            "validation_macro_f1": val_scores["macro_f1"],
            "train_accuracy": train_scores["accuracy"],
            "validation_accuracy": val_scores["accuracy"],
        })
        if val_scores["macro_f1"] > best_f1 + 1e-4:
            best_f1, best_epoch, waits = val_scores["macro_f1"], epoch, 0
        else:
            waits += 1
        if epoch >= 5 and waits >= patience:
            break
    return model, best_epoch, history


def select_epochs(real, train_idx, groups, pair_labels, task, classes, max_epochs, patience, fold):
    """Внутреннее разделение: подбор числа эпох без просмотра внешнего фолда."""
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + fold + 100)
    indices = np.asarray(train_idx)
    local_train, local_val = next(inner.split(
        real.iloc[indices], pair_labels[indices], groups[indices]
    ))
    a, b = indices[local_train], indices[local_val]
    if set(groups[a]) & set(groups[b]):
        raise RuntimeError("Одно заведение оказалось в обучении и внутренней валидации")
    y = real[task].to_numpy()
    if set(y[a]) != set(classes) or set(y[b]) != set(classes):
        raise RuntimeError(f"Во внутреннем разделе {fold} отсутствует класс {task}")
    vectorizer = make_vectorizer()
    X_train = vectorizer.fit_transform(real.iloc[a]["text"])
    X_val = vectorizer.transform(real.iloc[b]["text"])
    _, best_epoch, history = fit_epochs(
        X_train, y[a], classes, max_epochs, (X_val, y[b]), patience, fold
    )
    for row in history:
        row.update(task=task, fold=fold, inner_train_size=len(a), inner_validation_size=len(b))
    return best_epoch, history


def fit_full(text, labels, classes, epochs, fold):
    vectorizer = make_vectorizer()
    X = vectorizer.fit_transform(text)
    model, _, _ = fit_epochs(X, labels, classes, epochs, fold=fold)
    return vectorizer, model


def typo_noise(text, source_id, probability=0.05):
    """Фиксированная слабая опечатка в части русских слов для всех экспериментов."""
    seed = int.from_bytes(hashlib.sha256(f"{SEED}|{source_id}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    import re

    def change(match):
        word = match.group()
        if rng.random() >= probability:
            return word
        index = int(rng.integers(1, len(word) - 2))
        return word[:index] + word[index + 1] + word[index] + word[index + 2:]

    return re.sub(r"[А-Яа-яЁё]{5,}", change, text)


def write_class_reports(y_true, y_pred, classes, prefix):
    report = classification_report(y_true, y_pred, labels=classes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame([{"class": label, **report[label]} for label in classes]).to_csv(
        prefix.with_name(prefix.name + "_per_class.csv"), index=False, encoding="utf-8-sig"
    )
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        prefix.with_name(prefix.name + "_confusion.csv"), encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Фактически")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(prefix.with_name(prefix.name + "_confusion.png"), dpi=160)
    plt.close(fig)


def plot_history(history, task, output):
    data = pd.DataFrame(history)
    metrics = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (metric, title) in zip(axes, metrics):
        for split, color in [("train", "#2563eb"), ("validation", "#dc2626")]:
            column = f"{split}_{metric}"
            for _, fold_data in data.groupby("fold"):
                ax.plot(fold_data.epoch, fold_data[column], color=color, alpha=0.2)
            mean = data.groupby("epoch")[column].mean()
            ax.plot(mean.index, mean.values, color=color, linewidth=2, label=split)
        ax.set_title(title)
        ax.set_xlabel("Эпоха")
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle(f"{task}: обучение и внутренняя валидация ({data.fold.nunique()} фолдов)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def fold_summary(rows, task, metric):
    values = np.array([row[metric] for row in rows], dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    low, high = student_t.interval(0.95, len(values) - 1,
                                   loc=mean, scale=sd / np.sqrt(len(values))) if sd else (mean, mean)
    return {"task": task, "metric": metric, "mean": mean, "sd": sd,
            "ci95_low": float(low), "ci95_high": float(high),
            "ci_method": "t interval across folds", "folds": len(values)}


def joint_result(data, predictions, dataset):
    rubric_ok = data["rubrics"].to_numpy() == predictions["rubrics"]
    rating_ok = data["rating"].to_numpy() == predictions["rating"]
    both = rubric_ok & rating_ok
    return {
        "dataset": dataset,
        "n_reviews": len(data),
        "both_correct": int(both.sum()),
        "both_correct_share": float(both.mean()),
        "label_accuracy": float((rubric_ok.sum() + rating_ok.sum()) / (2 * len(data))),
        "hamming_loss": float((~rubric_ok).sum() + (~rating_ok).sum()) / (2 * len(data)),
        "only_rubric_correct": int((rubric_ok & ~rating_ok).sum()),
        "only_rating_correct": int((~rubric_ok & rating_ok).sum()),
        "neither_correct": int((~rubric_ok & ~rating_ok).sum()),
    }


def run(args):
    real = read_reviews(args.input, 6500)
    external = read_reviews(args.external, 1300)
    validate_split(real, external)
    if args.folds < 2 or args.max_epochs < 1 or args.patience < 1:
        raise ValueError("folds >= 2, max_epochs >= 1, patience >= 1")
    groups = business_groups(real)
    pair_labels = (real["rubrics"] + "|" + real["rating"]).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    splits = list(splitter.split(real, pair_labels, groups))
    for train_idx, val_idx in splits:
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise RuntimeError("Заведение оказалось в обучении и проверочном фолде")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    fold_ids = np.zeros(len(real), dtype=int)
    for fold, (_, val_idx) in enumerate(splits, 1):
        fold_ids[val_idx] = fold
    pd.DataFrame({"source_id": real["source_id"], "fold": fold_ids,
                  "business_group": groups}).to_csv(
        output / "fold_assignments.csv", index=False, encoding="utf-8-sig"
    )
    all_fold_rows, all_summaries, all_external, all_noisy, all_history = [], [], [], [], []
    oof_predictions, external_predictions, noisy_predictions = {}, {}, {}
    external_noisy = [typo_noise(text, sid) for text, sid
                      in zip(external["text"], external["source_id"])]

    for task in TASKS:
        y = real[task].to_numpy()
        y_external = external[task].to_numpy()
        classes = np.array(sorted(set(y)))
        fold_rows, best_epochs = [], []
        oof_pred = np.empty(len(real), dtype=object)
        print(f"\n{task}: {len(classes)} классов", flush=True)
        for fold, (train_idx, val_idx) in enumerate(splits, 1):
            started = time.perf_counter()
            with PeakMemory() as monitor:
                best_epoch, history = select_epochs(
                    real, train_idx, groups, pair_labels, task, classes,
                    args.max_epochs, args.patience, fold
                )
                vectorizer, classifier = fit_full(
                    real.iloc[train_idx]["text"], y[train_idx], classes,
                    best_epoch, fold
                )
                pred = classifier.predict(vectorizer.transform(real.iloc[val_idx]["text"]))
            oof_pred[val_idx] = pred
            measured = scores(y[val_idx], pred, classes)
            row = {"task": task, "fold": fold, "n_train": len(train_idx),
                   "n_validation": len(val_idx), "best_epoch": best_epoch,
                   "seconds": time.perf_counter() - started,
                   "peak_process_rss_mb": monitor.peak_mb, **measured}
            fold_rows.append(row)
            best_epochs.append(best_epoch)
            all_history.extend(history)
            print(f"  фолд {fold}/{args.folds}: epoch={best_epoch}, "
                  f"macro-F1={measured['macro_f1']:.4f}, accuracy={measured['accuracy']:.4f}",
                  flush=True)

        all_fold_rows.extend(fold_rows)
        oof_predictions[task] = oof_pred.copy()
        for metric in ("macro_f1", "accuracy"):
            all_summaries.append(fold_summary(fold_rows, task, metric))
        pd.DataFrame({"source_id": real["source_id"], "true": y,
                      "predicted": oof_pred, "fold": fold_ids}).to_csv(
            output / f"oof_predictions_{task}.csv", index=False, encoding="utf-8-sig"
        )
        write_class_reports(y, oof_pred, classes, output / f"oof_{task}")
        plot_history([row for row in all_history if row["task"] == task], task,
                     output / f"learning_curves_{task}.png")

        final_epochs = int(np.median(best_epochs) + 0.5)
        started = time.perf_counter()
        with PeakMemory() as monitor:
            vectorizer, classifier = fit_full(real["text"], y, classes,
                                              final_epochs, fold=0)
            pred = classifier.predict(vectorizer.transform(external["text"]))
            pred_noisy = classifier.predict(vectorizer.transform(external_noisy))
        duration = time.perf_counter() - started
        measured = scores(y_external, pred, classes)
        noisy = scores(y_external, pred_noisy, classes)
        external_predictions[task] = pred.copy()
        noisy_predictions[task] = pred_noisy.copy()
        all_external.append({"task": task, "train_size": len(real),
                             "external_size": len(external), "epochs": final_epochs,
                             "seconds": duration, "peak_process_rss_mb": monitor.peak_mb,
                             **measured})
        all_noisy.append({"task": task, "typo_probability_per_eligible_word": 0.05,
                          "macro_f1_clean": measured["macro_f1"],
                          "macro_f1_noisy": noisy["macro_f1"],
                          "macro_f1_drop": measured["macro_f1"] - noisy["macro_f1"],
                          "accuracy_clean": measured["accuracy"],
                          "accuracy_noisy": noisy["accuracy"]})
        pd.DataFrame({"source_id": external["source_id"], "true": y_external,
                      "predicted": pred, "predicted_noisy": pred_noisy}).to_csv(
            output / f"external_predictions_{task}.csv", index=False, encoding="utf-8-sig"
        )
        write_class_reports(y_external, pred, classes, output / f"external_{task}")
        joblib.dump({"vectorizer": vectorizer, "classifier": classifier,
                     "classes": classes, "task": task}, output / f"model_{task}.joblib")
        print(f"  внешние 1300: macro-F1={measured['macro_f1']:.4f}, "
              f"accuracy={measured['accuracy']:.4f}, epoch={final_epochs}", flush=True)

    joint = [joint_result(real, oof_predictions, "out_of_fold"),
             joint_result(external, external_predictions, "external"),
             joint_result(external, noisy_predictions, "external_typos")]
    pd.DataFrame(joint).to_csv(output / "joint_metrics.csv", index=False,
                               encoding="utf-8-sig")
    print(f"Обе метки верны одновременно на внешних 1300: "
          f"{joint[1]['both_correct']}/{joint[1]['n_reviews']} "
          f"({joint[1]['both_correct_share']:.1%})", flush=True)

    for name, rows in [("fold_metrics", all_fold_rows), ("fold_summary", all_summaries),
                       ("external_metrics", all_external), ("robustness", all_noisy),
                       ("inner_learning_history", all_history)]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False,
                                  encoding="utf-8-sig")
    manifest = {
        "model": "TF-IDF (word 1-2 grams) + SGDClassifier(loss=log_loss)",
        "seed": SEED, "n_folds": args.folds,
        "max_epochs": args.max_epochs, "patience": args.patience,
        "epoch_selection": "inner real validation macro-F1, refit outer train; median for final",
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "external_sha256": hashlib.sha256(args.external.read_bytes()).hexdigest(),
        "sklearn_version": __import__("sklearn").__version__,
        "external_business_overlap_not_checked": True,
        "synthetic_data_used": False,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False,
                                                       indent=2), encoding="utf-8")
    print(f"\nРезультаты записаны: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "final_real_6500.csv")
    parser.add_argument("--external", type=Path,
                        default=ROOT / "data" / "external_validation_1300.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output" / "baseline_text_6500")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
