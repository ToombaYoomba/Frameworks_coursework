import argparse
import collections
import hashlib
import math
import re
import unicodedata
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.exceptions import InconsistentVersionWarning


ROOT = Path(__file__).resolve().parents[2]
CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
HTML = re.compile(r"&(?:\w+|\#\d+);", re.I)
NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")
UNKNOWN = "\ufff0"


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(text.split())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(2 ** 20), b""):
            h.update(part)
    return h.hexdigest()


class CharLM:
    def __init__(self):
        self.counts = [None] + [collections.Counter() for _ in range(4)]
        self.contexts = [None] + [collections.Counter() for _ in range(3)]
        self.vocab = None
        self.total = 0

    def fit(self, texts):
        vocabulary = collections.Counter(ch for text in texts for ch in normalize(text))
        self.vocab = {ch for ch, n in vocabulary.items() if n >= 2}
        self.vocab.update((UNKNOWN, "$"))
        for text in texts:
            sequence = "^^^" + "".join(ch if ch in self.vocab else UNKNOWN
                                   for ch in normalize(text)) + "$"
            for index in range(3, len(sequence)):
                for order in range(1, 5):
                    token = sequence[index - order + 1:index + 1]
                    self.counts[order][token] += 1
                    if order > 1:
                        self.contexts[order - 1][token[:-1]] += 1
                self.total += 1
        return self

    def score(self, text):
        sequence = "^^^" + "".join(ch if ch in self.vocab else UNKNOWN
                                   for ch in normalize(text)) + "$"
        nll = 0.0
        for index in range(3, len(sequence)):
            c = sequence[index]
            prob = (self.counts[1][c] + 0.5) / (self.total + 0.5 * len(self.vocab))
            for order in range(2, 5):
                context = sequence[index - order + 1:index]
                token = context + c
                prob = (self.counts[order][token] + 5.0 * prob) / (
                    self.contexts[order - 1][context] + 5.0)
            nll -= math.log(prob)
        return nll / (len(sequence) - 3)


def indicators(texts):
    series = pd.Series(texts).fillna("").astype(str)
    return pd.DataFrame({
        "chars": series.str.len().to_numpy(),
        "words": series.str.findall(r"(?u)\b\w+\b").str.len().to_numpy(),
        "cjk": series.str.contains(CJK).to_numpy(),
        "html_entity": series.str.contains(HTML).to_numpy(),
        "music_note": series.str.contains("♪", regex=False).to_numpy(),
    })


def paired_cosine(synthetic):
    indices = synthetic["method"].isin(["backtranslation", "paraphrase"])
    rows = synthetic.loc[indices]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=55000, sublinear_tf=True)
    x = vectorizer.fit_transform(pd.concat([rows["source_text"],
                                             rows["synthetic_text"]]))
    n = len(rows)
    values = np.asarray(x[:n].multiply(x[n:]).sum(axis=1)).ravel()
    result = np.full(len(synthetic), np.nan)
    result[np.flatnonzero(indices)] = values
    return result


def paired_bootstrap(real, synthetic, iterations=400):
    rng = np.random.default_rng(42)
    by_pair = {key: group["nll_per_char"].to_numpy()
               for key, group in real.groupby(["rubrics", "rating"])}
    synth_groups = [(key, group["nll_per_char"].to_numpy())
                    for key, group in synthetic.groupby(["rubrics", "rating"])]
    expected = sum(len(s) * by_pair[key].mean() for key, s in synth_groups) / len(synthetic)
    delta = synthetic["nll_per_char"].mean() - expected
    distribution = np.empty(iterations)
    for i in range(iterations):
        total = 0.0
        for key, values in synth_groups:
            n = len(values)
            total += rng.choice(values, n, replace=True).sum()
            total -= rng.choice(by_pair[key], n, replace=True).sum()
        distribution[i] = total / len(synthetic)
    return expected, delta, *np.quantile(distribution, [.025, .975])


def tsne_chart(real, synthetic, out):
    samples = [real.sample(300, random_state=2026).assign(group="Реальные")]
    for method in ("backtranslation", "paraphrase", "generation"):
        samples.append(synthetic[synthetic["method"].eq(method)].sample(
            300, random_state=2026).assign(group=method))
    frame = pd.concat(samples, ignore_index=True)
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=18000,
                        sublinear_tf=True).fit_transform(frame["text"])
    x = TruncatedSVD(n_components=40, random_state=42).fit_transform(x)
    projection = TSNE(n_components=2, perplexity=35, init="pca",
                      learning_rate="auto", random_state=42).fit_transform(x)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in frame["group"].unique():
        mask = frame["group"].eq(name).to_numpy()
        ax.scatter(projection[mask, 0], projection[mask, 1], s=10,
                   alpha=.48, label=name)
    ax.set(title="t-SNE текстов: TF-IDF → SVD (40) → t-SNE",
           xlabel="Компонента 1", ylabel="Компонента 2")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def model_screening(root, synthetic, external, out):
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    saved = root / "text" / "models" / "baseline_text_6500"
    results = synthetic[["task_id", "source_id", "method", "rubrics", "rating"]].copy()
    for task in ("rubrics", "rating"):
        fitted = joblib.load(saved / f"model_{task}.joblib")
        vectorizer = fitted["vectorizer"]
        classifier = fitted["classifier"]
        observed = classifier.predict(vectorizer.transform(external["text"]))
        previous = pd.read_csv(saved / f"external_predictions_{task}.csv",
                               dtype=str)["predicted"].to_numpy()
        if not np.array_equal(observed, previous):
            raise RuntimeError(f"Сохранённая модель {task} изменила прогнозы для внешних 1300")
        results[f"baseline_pred_{task}"] = classifier.predict(
            vectorizer.transform(synthetic["synthetic_text"]))
        results[f"baseline_agrees_{task}"] = results[f"baseline_pred_{task}"].eq(
            results[task])
    results.to_csv(out / "model_screening.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame([{
        "method": method,
        "count": len(group),
        "rubric_agreement": group["baseline_agrees_rubrics"].mean(),
        "rating_agreement": group["baseline_agrees_rating"].mean(),
        "both_agreement": (group["baseline_agrees_rubrics"] &
                           group["baseline_agrees_rating"]).mean(),
    } for method, group in results.groupby("method")])
    summary.to_csv(out / "model_screening_summary.csv", index=False,
                   encoding="utf-8-sig")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Оценка синтетических отзывов")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = args.output_dir or root / "text" / "synth_gen" / "quality_report"
    out.mkdir(parents=True, exist_ok=True)
    source = root / "text" / "source"
    input_files = {
        "base": source / "base_filtered.parquet",
        "real": source / "final_real_6500.csv",
        "external": source / "external_validation_1300.csv",
        "synthetic": root / "text" / "synth_gen" / "final_text_6500" / "synthetic_candidates.csv",
    }
    base = pd.read_parquet(input_files["base"])
    real = pd.read_csv(input_files["real"], dtype=str).fillna("")
    external = pd.read_csv(input_files["external"], dtype=str).fillna("")
    synthetic = pd.read_csv(input_files["synthetic"], dtype=str).fillna("")
    if len(real) != 6500 or len(synthetic) != 6500:
        raise ValueError("Ожидается по 6500 исходных и синтетических отзывов")
    real_keys = real["text"].map(normalize)
    synth_keys = synthetic["synthetic_text"].map(normalize)
    external_keys = external["text"].map(normalize)
    if real.groupby(["rubrics", "rating"]).size().to_dict() != synthetic.groupby(
            ["rubrics", "rating"]).size().to_dict():
        raise ValueError("Синтетика не совпадает с исходными 6500 по парам классов")
    blocked_ids = set(real["source_id"]) | set(external["source_id"])
    blocked_texts = set(real_keys) | set(external_keys)
    pool = base.loc[~base["source_id"].isin(blocked_ids)].copy()
    pool = pool.loc[~pool["text"].map(normalize).isin(blocked_texts)]
    pool = pool.drop_duplicates("text")
    training = pool.sample(min(len(pool), 15000), random_state=42)["text"].fillna("").astype(str).tolist()
    lm = CharLM().fit(training)
    real = real.copy()
    synthetic = synthetic.copy()
    real["nll_per_char"] = [lm.score(text) for text in real["text"]]
    synthetic["nll_per_char"] = [lm.score(text) for text in synthetic["synthetic_text"]]
    real["char_ppl"] = np.exp(real["nll_per_char"])
    synthetic["char_ppl"] = np.exp(synthetic["nll_per_char"])
    synthetic["source_tfidf_cosine"] = paired_cosine(synthetic)
    real_features = indicators(real["text"])
    synth_features = indicators(synthetic["synthetic_text"])
    for feature in real_features:
        real[feature] = real_features[feature].to_numpy()
        synthetic[feature] = synth_features[feature].to_numpy()
    synthetic["number_preserved"] = [
        sorted(NUMBERS.findall(source_text)) == sorted(NUMBERS.findall(text))
        if method != "generation" else pd.NA
        for source_text, text, method in zip(synthetic["source_text"],
                                             synthetic["synthetic_text"], synthetic["method"])
    ]
    synthetic["source_has_numbers"] = synthetic["source_text"].str.contains(NUMBERS)
    method_order = ["real", "backtranslation", "paraphrase", "generation", "synthetic_all"]
    comparison = []
    for name in method_order:
        frame = real if name == "real" else (synthetic if name == "synthetic_all" else
                  synthetic[synthetic["method"].eq(name)])
        entry = {"group": name, "n": len(frame),
                 "median_chars": float(frame["chars"].median()),
                 "mean_chars": float(frame["chars"].mean()),
                 "median_words": float(frame["words"].median()),
                 "mean_nll_per_char": float(frame["nll_per_char"].mean()),
                 "char_ppl": float(np.exp(frame["nll_per_char"].mean())),
                 "median_char_ppl": float(frame["char_ppl"].median()),
                 "cjk_count": int(frame["cjk"].sum()),
                 "html_entity_count": int(frame["html_entity"].sum()),
                 "music_note_count": int(frame["music_note"].sum()),
                 "normalized_duplicates": int(frame["text" if name == "real" else "synthetic_text"].map(normalize).duplicated().sum()),
                 "source_tfidf_cosine_median": float(frame["source_tfidf_cosine"].median())
                      if name in ("backtranslation", "paraphrase") else np.nan,
                 "number_preserved_share": float(frame.loc[
                     frame["source_has_numbers"], "number_preserved"].mean())
                      if name in ("backtranslation", "paraphrase") else np.nan,
                 "number_source_count": int(frame["source_has_numbers"].sum())
                      if name in ("backtranslation", "paraphrase") else np.nan}
        if name != "real":
            matched, delta, low, high = paired_bootstrap(real, frame)
            entry.update({"matched_real_char_ppl": float(np.exp(matched)),
                          "nll_delta_vs_matched_real": float(delta),
                          "nll_delta_ci95_low": float(low),
                          "nll_delta_ci95_high": float(high)})
        comparison.append(entry)
    pd.DataFrame(comparison).to_csv(out / "quality_summary.csv", index=False, encoding="utf-8-sig")
    overlap = pd.DataFrame([{
        "normalized_overlap_real": len(set(real_keys) & set(synth_keys)),
        "normalized_overlap_external": len(set(external_keys) & set(synth_keys)),
        "normalized_synthetic_duplicates": int(synth_keys.duplicated().sum()),
        "real_duplicate_count": int(real_keys.duplicated().sum()),
        "reference_lm_training_reviews": len(training),
        "char_ngram_order": 4,
        "reference_lm_excludes_real_6500_and_external_1300": True,
        "real_sha256": sha256(input_files["real"]),
        "synthetic_sha256": sha256(input_files["synthetic"]),
    }])
    overlap.to_csv(out / "quality_checks.csv", index=False, encoding="utf-8-sig")
    counts = real.groupby(["rubrics", "rating"]).size().rename("real").to_frame().join(
        synthetic.groupby(["rubrics", "rating"]).size().rename("synthetic"))
    counts.to_csv(out / "pair_counts.csv", encoding="utf-8-sig")
    synthetic[["task_id", "source_id", "rubrics", "rating", "method", "status",
               "chars", "words", "nll_per_char", "char_ppl", "source_tfidf_cosine",
               "number_preserved", "source_has_numbers", "cjk", "html_entity", "music_note"]].to_csv(
                   out / "synthetic_diagnostics.csv", index=False, encoding="utf-8-sig")
    screening = model_screening(root, synthetic, external, out)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    groups = [real["chars"], *[synthetic.loc[synthetic["method"].eq(m), "chars"]
                                for m in ("backtranslation", "paraphrase", "generation")]]
    labels = ["Реальные", "Обратный перевод", "Перефразирование", "Генерация"]
    axes[0].boxplot(groups, labels=labels, showfliers=False)
    axes[0].set_ylabel("Число символов")
    axes[0].tick_params(axis="x", labelrotation=25)
    groups = [real["char_ppl"], *[synthetic.loc[synthetic["method"].eq(m), "char_ppl"]
                                   for m in ("backtranslation", "paraphrase", "generation")]]
    axes[1].boxplot(groups, labels=labels, showfliers=False)
    axes[1].set_ylabel("Символьная перплексия")
    axes[1].tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(out / "length_and_char_ppl.png", dpi=180)
    plt.close(fig)
    real_plot = real.rename(columns={"text": "text"})
    synth_plot = synthetic.rename(columns={"synthetic_text": "text"})
    tsne_chart(real_plot, synth_plot, out / "tsne_texts.png")
    print(pd.DataFrame(comparison).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nExact overlaps and duplicates:", overlap.iloc[0][[
        "normalized_overlap_real", "normalized_overlap_external",
        "normalized_synthetic_duplicates"]].to_dict())
    print("\nModel screening:\n", screening.to_string(index=False))
    print("Saved to", out)


if __name__ == "__main__":
    main()
