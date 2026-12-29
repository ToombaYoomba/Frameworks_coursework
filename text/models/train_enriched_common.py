"""Общая реализация пяти вариантов обогащения текстового датасета.

Пять отдельных файлов train_*.py задают состав данных и вызывают main().
Требуется обновлённый train_baseline_text.py в той же папке: из него берутся
точно такие же TF-IDF, SGDClassifier, метрики, графики и правила эпох.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import train_baseline_text as base


ROOT = Path(__file__).resolve().parent
REAL = ROOT / "data" / "final_real_6500.csv"
EXTERNAL = ROOT / "data" / "external_validation_1300.csv"
MANUAL = ROOT / "text" / "reviews_natural.csv"
SMALL_SYNTHETIC = ROOT / "output" / "final_text_6500" / "synthetic_balanced_500.csv"
FULL_SYNTHETIC = ROOT / "output" / "final_text_6500" / "synthetic_candidates.csv"
OUTPUT_ROOT = ROOT / "output" / "experiments_text_6500"

VARIANTS = {
    "manual": (True, None, 500),
    "synthetic_500": (False, SMALL_SYNTHETIC, 500),
    "joint_500": (True, SMALL_SYNTHETIC, 1000),
    "synthetic_full": (False, FULL_SYNTHETIC, 6500),
    "full_set": (True, FULL_SYNTHETIC, 7000),
}


def normalized(values):
    return values.fillna("").astype(str).str.strip().str.casefold().str.replace(
        r"\s+", " ", regex=True
    )


def check_labels(data, name, real):
    if data["text"].eq("").any() or data["source_id"].eq("").any():
        raise ValueError(f"В {name} есть пустой текст или идентификатор")
    for task in base.TASKS:
        if not data[task].isin(real[task].unique()).all():
            raise ValueError(f"В {name} есть неизвестные метки {task}")
    if data["source_id"].duplicated().any() or normalized(data["text"]).duplicated().any():
        raise ValueError(f"В {name} повторяются ID или тексты")


def read_manual(path, real):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден ручной набор: {path}")
    data = pd.read_csv(path, dtype=str).fillna("")
    required = {"source_url", "text", "rubrics", "rating", "name_ru", "address"}
    if not required.issubset(data.columns):
        raise ValueError(f"В {path} нет колонок: {sorted(required - set(data.columns))}")
    if len(data) != 500 or data["source_url"].eq("").any() or data["source_url"].duplicated().any():
        raise ValueError("Ожидалось 500 ручных отзывов с уникальными source_url")
    data["source_id"] = ["manual:" + hashlib.sha256(url.encode()).hexdigest()[:20]
                         for url in data["source_url"]]
    data = data.loc[:, ["source_id", "text", "rubrics", "rating", "name_ru", "address"]].copy()
    for column in data.columns:
        data[column] = data[column].str.strip()
    check_labels(data, path.name, real)
    return data


def read_synthetic(path, expected, real):
    if not path.is_file():
        raise FileNotFoundError(f"Не найдена синтетика: {path}. Запустите select_synthetic_500.py")
    data = pd.read_csv(path, dtype=str).fillna("")
    required = {"task_id", "source_id", "synthetic_text", "rating", "rubrics", "method", "status"}
    if not required.issubset(data.columns):
        raise ValueError(f"В {path} нет колонок: {sorted(required - set(data.columns))}")
    if len(data) != expected or not data["status"].eq("candidate").all():
        raise ValueError(f"В {path} ожидалось {expected} принятых кандидатов")
    if expected == 500:
        counts = data.groupby(["rubrics", "rating"]).size()
        if len(counts) != 25 or not counts.eq(20).all():
            raise ValueError("Выборка 500 должна содержать по 20 отзывов на пару")
        if data["source_id"].duplicated().any():
            raise ValueError("В выборке 500 повторяется исходный source_id")
    data["origin_source_id"] = data["source_id"]
    data["source_id"] = "synthetic:" + data["method"] + "|" + data["task_id"]
    data = data.rename(columns={"synthetic_text": "text"})
    data = data.loc[:, ["source_id", "origin_source_id", "text", "rubrics", "rating", "method"]].copy()
    for column in data.columns:
        data[column] = data[column].str.strip()
    check_labels(data, path.name, real)
    if not data["origin_source_id"].isin(real["source_id"]).all():
        raise ValueError("Синтетика ссылается на источник вне выбранных 6500")
    return data


def make_extras(variant, real, external):
    use_manual, synthetic_path, expected = VARIANTS[variant]
    manual = read_manual(MANUAL, real) if use_manual else None
    synthetic = read_synthetic(synthetic_path, 500 if synthetic_path == SMALL_SYNTHETIC else 6500,
                               real) if synthetic_path is not None else None
    parts = []
    if manual is not None:
        parts.append(manual[["source_id", "text", "rubrics", "rating"]])
    if synthetic is not None:
        parts.append(synthetic[["source_id", "text", "rubrics", "rating"]])
    extras = pd.concat(parts, ignore_index=True)
    if len(extras) != expected:
        raise RuntimeError(f"Для {variant} ожидалось {expected} добавок, найдено {len(extras)}")
    if extras["source_id"].duplicated().any() or normalized(extras["text"]).duplicated().any():
        raise ValueError("Добавки содержат повторные идентификаторы или тексты")
    for name, other in [("основные 6500", real), ("внешние 1300", external)]:
        if set(normalized(extras["text"])) & set(normalized(other["text"])):
            raise ValueError(f"Тексты обогащения пересекаются с {name}")
    return extras, manual, synthetic


def concat_training(real, indices, extras, task):
    source = real.iloc[indices] if indices is not None else real
    texts = pd.concat([source["text"], extras["text"]], ignore_index=True)
    labels = pd.concat([source[task], extras[task]], ignore_index=True).to_numpy()
    return texts, labels


def choose_epochs(real, train_idx, groups, pair_labels, extras, task, classes,
                  max_epochs, patience, fold):
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=base.SEED + fold + 100)
    indices = np.asarray(train_idx)
    local_train, local_val = next(inner.split(
        real.iloc[indices], pair_labels[indices], groups[indices]
    ))
    a, b = indices[local_train], indices[local_val]
    if set(groups[a]) & set(groups[b]):
        raise RuntimeError("Одно заведение оказалось по обе стороны внутреннего разделения")
    texts, labels = concat_training(real, a, extras, task)
    y = real[task].to_numpy()
    if set(y[a]) != set(classes) or set(y[b]) != set(classes):
        raise ValueError(f"Класс {task} отсутствует во внутреннем разделе {fold}")
    vectorizer = base.make_vectorizer()
    X_train = vectorizer.fit_transform(texts)
    X_val = vectorizer.transform(real.iloc[b]["text"])
    _, best_epoch, history = base.fit_epochs(
        X_train, labels, classes, max_epochs, (X_val, y[b]), patience, fold
    )
    for row in history:
        row.update(task=task, fold=fold, inner_train_size=len(a) + len(extras),
                   inner_validation_size=len(b))
    return best_epoch, history


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_variant(variant, args):
    real = base.read_reviews(args.input, 6500)
    external = base.read_reviews(args.external, 1300)
    base.validate_split(real, external)
    extras, manual, synthetic = make_extras(variant, real, external)
    if args.folds < 2 or args.max_epochs < 1 or args.patience < 1:
        raise ValueError("folds >= 2, max_epochs >= 1, patience >= 1")
    groups = base.business_groups(real)
    pair_labels = (real["rubrics"] + "|" + real["rating"]).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=base.SEED)
    splits = list(splitter.split(real, pair_labels, groups))
    fold_ids = np.zeros(len(real), dtype=int)
    diagnostics = []
    manual_groups = None
    if manual is not None:
        manual_groups = (manual["name_ru"].str.casefold() + "|"
                         + manual["address"].str.casefold()).to_numpy()
    for fold, (train_idx, val_idx) in enumerate(splits, 1):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise RuntimeError("Одно заведение оказалось по обе стороны фолда")
        fold_ids[val_idx] = fold
        val_groups = set(groups[val_idx])
        diagnostics.append({
            "fold": fold,
            "manual_same_business_as_validation": int(np.isin(manual_groups, list(val_groups)).sum())
            if manual_groups is not None else 0,
            "synthetic_origin_in_validation": int(synthetic["origin_source_id"].isin(
                real.iloc[val_idx]["source_id"]).sum()) if synthetic is not None else 0,
        })

    output = args.output_dir or OUTPUT_ROOT / variant
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"source_id": real["source_id"], "fold": fold_ids,
                  "business_group": groups}).to_csv(
        output / "fold_assignments.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(diagnostics).to_csv(output / "cv_overlap_diagnostics.csv", index=False,
                                     encoding="utf-8-sig")
    all_fold_rows, all_summaries, all_external, all_noisy, all_history = [], [], [], [], []
    oof_predictions, external_predictions, noisy_predictions = {}, {}, {}
    external_noisy = [base.typo_noise(text, sid) for text, sid
                      in zip(external["text"], external["source_id"])]
    print(f"\nВариант {variant}: 6500 исходных + {len(extras)} добавок", flush=True)
    if manual is not None:
        print("Ручные метки берутся из rating/rubrics в reviews_natural.csv; "
              "согласованная разметка всех 500 не предоставлена.", flush=True)
    if synthetic is not None:
        print("ВНИМАНИЕ: синтетика создавалась с доступом ко всем 6500; "
              "CV-фолды описательные, основной результат — на внешних 1300.", flush=True)
        print("Статус candidate не означает ручную проверку качества текста.", flush=True)

    for task in base.TASKS:
        y = real[task].to_numpy()
        y_external = external[task].to_numpy()
        classes = np.array(sorted(set(y)))
        fold_rows, best_epochs = [], []
        oof_pred = np.empty(len(real), dtype=object)
        print(f"{task}: {len(classes)} классов", flush=True)
        for fold, (train_idx, val_idx) in enumerate(splits, 1):
            started = time.perf_counter()
            with base.PeakMemory() as monitor:
                best_epoch, history = choose_epochs(
                    real, train_idx, groups, pair_labels, extras, task, classes,
                    args.max_epochs, args.patience, fold
                )
                texts, labels = concat_training(real, train_idx, extras, task)
                vectorizer, classifier = base.fit_full(texts, labels, classes,
                                                       best_epoch, fold)
                pred = classifier.predict(vectorizer.transform(real.iloc[val_idx]["text"]))
            oof_pred[val_idx] = pred
            measured = base.scores(y[val_idx], pred, classes)
            row = {"variant": variant, "task": task, "fold": fold,
                   "n_train": len(train_idx) + len(extras), "n_validation": len(val_idx),
                   "best_epoch": best_epoch, "seconds": time.perf_counter() - started,
                   "peak_process_rss_mb": monitor.peak_mb, **measured}
            fold_rows.append(row)
            best_epochs.append(best_epoch)
            all_history.extend(history)
            print(f"  фолд {fold}/{args.folds}: epoch={best_epoch}, "
                  f"macro-F1={measured['macro_f1']:.4f}, accuracy={measured['accuracy']:.4f}",
                  flush=True)

        oof_predictions[task] = oof_pred.copy()
        all_fold_rows.extend(fold_rows)
        for metric in ("macro_f1", "accuracy"):
            all_summaries.append({"variant": variant,
                                  **base.fold_summary(fold_rows, task, metric)})
        pd.DataFrame({"source_id": real["source_id"], "true": y,
                      "predicted": oof_pred, "fold": fold_ids}).to_csv(
            output / f"oof_predictions_{task}.csv", index=False, encoding="utf-8-sig"
        )
        base.write_class_reports(y, oof_pred, classes, output / f"oof_{task}")
        base.plot_history([row for row in all_history if row["task"] == task], task,
                          output / f"learning_curves_{task}.png")

        final_epochs = int(np.median(best_epochs) + 0.5)
        started = time.perf_counter()
        with base.PeakMemory() as monitor:
            texts, labels = concat_training(real, None, extras, task)
            vectorizer, classifier = base.fit_full(texts, labels, classes,
                                                   final_epochs, fold=0)
            pred = classifier.predict(vectorizer.transform(external["text"]))
            pred_noisy = classifier.predict(vectorizer.transform(external_noisy))
        measured = base.scores(y_external, pred, classes)
        noisy = base.scores(y_external, pred_noisy, classes)
        external_predictions[task] = pred.copy()
        noisy_predictions[task] = pred_noisy.copy()
        all_external.append({"variant": variant, "task": task,
                             "train_size": len(real) + len(extras),
                             "external_size": len(external), "epochs": final_epochs,
                             "seconds": time.perf_counter() - started,
                             "peak_process_rss_mb": monitor.peak_mb, **measured})
        all_noisy.append({"variant": variant, "task": task,
                          "typo_probability_per_eligible_word": 0.05,
                          "macro_f1_clean": measured["macro_f1"],
                          "macro_f1_noisy": noisy["macro_f1"],
                          "macro_f1_drop": measured["macro_f1"] - noisy["macro_f1"],
                          "accuracy_clean": measured["accuracy"],
                          "accuracy_noisy": noisy["accuracy"]})
        pd.DataFrame({"source_id": external["source_id"], "true": y_external,
                      "predicted": pred, "predicted_noisy": pred_noisy}).to_csv(
            output / f"external_predictions_{task}.csv", index=False, encoding="utf-8-sig"
        )
        base.write_class_reports(y_external, pred, classes, output / f"external_{task}")
        joblib.dump({"vectorizer": vectorizer, "classifier": classifier,
                     "classes": classes, "task": task, "variant": variant},
                    output / f"model_{task}.joblib")
        print(f"  внешние 1300: macro-F1={measured['macro_f1']:.4f}, "
              f"accuracy={measured['accuracy']:.4f}, epoch={final_epochs}", flush=True)

    joint = [base.joint_result(real, oof_predictions, "out_of_fold"),
             base.joint_result(external, external_predictions, "external"),
             base.joint_result(external, noisy_predictions, "external_typos")]
    for row in joint:
        row["variant"] = variant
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
        "variant": variant,
        "model": "TF-IDF (word 1-2 grams) + SGDClassifier(loss=log_loss)",
        "seed": base.SEED, "n_folds": args.folds, "max_epochs": args.max_epochs,
        "patience": args.patience,
        "epoch_selection": "inner real validation macro-F1; median best epoch for final model",
        "original_count": len(real), "manual_count": 0 if manual is None else len(manual),
        "synthetic_count": 0 if synthetic is None else len(synthetic),
        "input_sha256": sha256_file(args.input),
        "external_sha256": sha256_file(args.external),
        "manual_sha256": sha256_file(MANUAL) if manual is not None else None,
        "synthetic_sha256": sha256_file(VARIANTS[variant][1]) if synthetic is not None else None,
        "synthetic_fold_leakage_possible": synthetic is not None,
        "manual_business_overlap_with_cv": any(
            row["manual_same_business_as_validation"] > 0 for row in diagnostics
        ),
        "manual_labels": "rating and rubrics columns from reviews_natural.csv, not adjudicated"
        if manual is not None else None,
        "sklearn_version": __import__("sklearn").__version__,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False,
                                                       indent=2), encoding="utf-8")
    print(f"Результаты записаны: {output}", flush=True)


def main(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Неизвестный вариант: {variant}")
    parser = argparse.ArgumentParser(description=f"Обучение: {variant}")
    parser.add_argument("--input", type=Path, default=REAL)
    parser.add_argument("--external", type=Path, default=EXTERNAL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    run_variant(variant, parser.parse_args())


def summarize_all():
    paths = {"baseline": ROOT / "output" / "baseline_text_6500"}
    paths.update({name: OUTPUT_ROOT / name for name in VARIANTS})
    tables = {"external_metrics": [], "joint_metrics": [], "fold_summary": [],
              "robustness": []}
    reference = None
    for variant, directory in paths.items():
        manifest_path = directory / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Для сравнения шести вариантов не найден {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        signature = tuple(manifest[key] for key in (
            "input_sha256", "external_sha256", "seed", "n_folds", "max_epochs", "patience", "model"
        ))
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError(f"Исходные 6500 или внешние 1300 изменились для {variant}")
        for name, items in tables.items():
            data = pd.read_csv(directory / f"{name}.csv")
            if name == "joint_metrics":
                data = data.loc[data["dataset"].eq("external")].copy()
            data["variant"] = variant
            data["cv_leakage_warning"] = bool(
                manifest.get("synthetic_fold_leakage_possible", False)
                or manifest.get("manual_business_overlap_with_cv", False)
            )
            items.append(data)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, items in tables.items():
        path = OUTPUT_ROOT / f"comparison_{name}.csv"
        pd.concat(items, ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Сравнение: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сводка шести текстовых экспериментов")
    parser.add_argument("--summarize", action="store_true", required=True)
    parser.parse_args()
    summarize_all()
