"""Выбрать независимые реальные отзывы вне исходных 6500.

Положить скрипт в корень проекта рядом с run_text_pipeline.py и запустить:
    ./.venv/Scripts/python.exe select_external_validation.py

Вход: data/base_filtered.parquet, data/final_real_6500.csv.
Если уже существует output/final_text_6500/synthetic_candidates.csv, его
тексты также исключаются при проверке точных совпадений.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data" / "base_filtered.parquet"
SELECTED = ROOT / "data" / "final_real_6500.csv"
SYNTHETIC = ROOT / "output" / "final_text_6500" / "synthetic_candidates.csv"
VALIDATION_SIZE = 1300  # Можно изменить до первого запуска.
SEED = 43
OUTPUT = ROOT / "data" / f"external_validation_{VALIDATION_SIZE}.csv"
REPORT = ROOT / "output" / f"external_validation_{VALIDATION_SIZE}_report.csv"

REQUIRED = {"source_id", "text", "rubrics", "rating"}
RATINGS = {1, 2, 3, 4, 5}
MIN_LENGTH, MAX_LENGTH = 10, 800


def normalized(values):
    return values.fillna("").astype(str).str.strip().str.casefold().str.replace(
        r"\s+", " ", regex=True
    )


def load_real(path, parquet=False):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден входной файл: {path}")
    data = pd.read_parquet(path) if parquet else pd.read_csv(path, dtype={"source_id": str})
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"В {path} нет колонок: {sorted(missing)}")
    data = data.loc[:, ["source_id", "text", "rubrics", "rating"]].copy()
    data["source_id"] = data["source_id"].fillna("").astype(str).str.strip()
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["rubrics"] = data["rubrics"].fillna("").astype(str).str.strip()
    rating = pd.to_numeric(data["rating"], errors="coerce")
    if (data["source_id"].eq("").any() or data["source_id"].duplicated().any()
            or not rating.isin(RATINGS).all()):
        raise ValueError(f"В {path} неуникальные/пустые source_id или неверный рейтинг")
    data["rating"] = rating.astype(int)
    data["_normalized"] = normalized(data["text"])
    return data


def quotas(selected_counts, capacities, size, seed):
    """Квоты по распределению выбранных 6500 с переносом дефицита редких пар."""
    usable = sum(capacities.get(key, 0) for key in selected_counts)
    if usable < size:
        raise ValueError(
            f"Вне выбранных 6500 доступно только {usable} "
            f"уникальных отзывов; нужно {size}"
        )
    keys = list(selected_counts)
    ideals = {key: size * selected_counts[key] / sum(selected_counts.values()) for key in keys}
    allocated = {key: min(capacities.get(key, 0), math.floor(ideals[key])) for key in keys}
    rng = np.random.default_rng(seed)
    tie_breakers = {key: float(rng.random()) for key in keys}
    remaining = size - sum(allocated.values())
    while remaining:
        available = [key for key in keys if allocated[key] < capacities.get(key, 0)]
        if not available:
            raise RuntimeError("Не удалось распределить квоты внешней выборки")
        key = min(available, key=lambda item: (allocated[item] - ideals[item], tie_breakers[item]))
        allocated[key] += 1
        remaining -= 1
    return allocated


def select_external(base, selected, size=VALIDATION_SIZE, seed=SEED, synthetic_texts=None):
    if size < 1:
        raise ValueError("VALIDATION_SIZE должен быть положительным")
    if not selected["source_id"].isin(base["source_id"]).all():
        raise ValueError("В final_real_6500.csv есть source_id вне base_filtered.parquet")
    original = base.set_index("source_id").loc[selected["source_id"]]
    if (original["_normalized"].tolist() != selected["_normalized"].tolist()
            or original["rubrics"].tolist() != selected["rubrics"].tolist()
            or original["rating"].tolist() != selected["rating"].tolist()):
        raise ValueError("final_real_6500.csv не соответствует base_filtered.parquet")

    blocked = set(selected["_normalized"])
    if synthetic_texts is not None:
        blocked.update(normalized(synthetic_texts))
    pool = base.loc[
        ~base["source_id"].isin(selected["source_id"])
        & ~base["_normalized"].isin(blocked)
        & base["text"].str.len().between(MIN_LENGTH, MAX_LENGTH)
        & base["rubrics"].isin(selected["rubrics"].unique())
    ].drop_duplicates("_normalized").copy()

    selected_counts = selected.groupby(["rubrics", "rating"]).size().to_dict()
    capacities = pool.groupby(["rubrics", "rating"]).size().to_dict()
    allocation = quotas(selected_counts, capacities, size, seed)
    rng = np.random.default_rng(seed)
    parts = []
    for pair, amount in allocation.items():
        if amount:
            group = pool.loc[pool["rubrics"].eq(pair[0]) & pool["rating"].eq(pair[1])]
            parts.append(group.sample(n=amount, random_state=int(rng.integers(0, 2**32 - 1))))
    result = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    assert len(result) == size
    assert result["source_id"].is_unique and result["_normalized"].is_unique
    assert not result["source_id"].isin(selected["source_id"]).any()
    assert not result["_normalized"].isin(blocked).any()

    report = pd.DataFrame([
        {"rubrics": pair[0], "rating": pair[1], "in_original_6500": count,
         "available_outside_6500": capacities.get(pair, 0), "selected_for_validation": allocation[pair]}
        for pair, count in selected_counts.items()
    ])
    return result.drop(columns="_normalized"), report


def save_new_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path, dtype=str).fillna("")
        current = data.astype(str)
        if existing.columns.tolist() != current.columns.tolist() or not existing.equals(current):
            raise FileExistsError(f"Файл уже существует и отличается: {path}. Переместите старый файл.")
        print(f"Проверен существующий файл: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        data.to_csv(file, index=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def main():
    base = load_real(BASE, parquet=True)
    selected = load_real(SELECTED)
    if len(selected) != 6500:
        raise ValueError(f"Ожидалось 6500 выбранных реальных отзывов, найдено {len(selected)}")
    synthetic_texts = None
    if SYNTHETIC.is_file():
        generated = pd.read_csv(SYNTHETIC, usecols=["synthetic_text"], dtype=str)
        synthetic_texts = generated["synthetic_text"]
        print(f"Проверка точных совпадений с синтетикой: {len(generated)} текстов")
    else:
        print(f"Синтетика не найдена ({SYNTHETIC}); проверяются только исходные 6500")

    result, report = select_external(base, selected, VALIDATION_SIZE, SEED, synthetic_texts)
    save_new_csv(result, OUTPUT)
    save_new_csv(report, REPORT)
    print(f"Внешняя валидационная выборка: {len(result)}; {OUTPUT}")
    print(report.to_string(index=False))
    missing_pairs = report.loc[report["selected_for_validation"].eq(0)]
    if not missing_pairs.empty:
        print("Внимание: для некоторых пар нет примеров вне исходных 6500; см. отчёт.")


if __name__ == "__main__":
    main()
