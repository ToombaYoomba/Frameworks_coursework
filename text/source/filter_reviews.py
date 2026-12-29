import argparse
from pathlib import Path

import pandas as pd

TARGET_RUBRICS = (
    "Пункт выдачи",
    "Аптека",
    "Гостиница",
    "Музей",
    "Автосервис, автотехцентр",
)


def choose_rubric(value):
    if pd.isna(value):
        return None

    labels = {part.strip().casefold() for part in str(value).split(";")}
    matches = [
        rubric for rubric in TARGET_RUBRICS
        if rubric.casefold() in labels
    ]
    return matches[0] if len(matches) == 1 else None


def main():
    root = Path(__file__).resolve().parent
    input_path = root / "source_dataset.parquet"
    output_path = root / "base_filtered.parquet"

    data = pd.read_parquet(input_path)
    required = {"text", "rating", "rubrics"}
    if not required.issubset(data.columns):
        raise ValueError(f"В Parquet нужны колонки: {sorted(required)}")

    if "source_id" not in data.columns:
        data["source_id"] = [f"geo2023_{i}" for i in range(len(data))]

    target = data["rubrics"].map(choose_rubric)
    rating = pd.to_numeric(data["rating"], errors="coerce")
    has_text = data["text"].notna() & data["text"].astype(str).str.strip().ne("")
    keep = target.notna() & rating.isin([1, 2, 3, 4, 5]) & has_text

    filtered = data.loc[keep].copy()
    filtered["source_rubrics"] = filtered["rubrics"]
    filtered["rubrics"] = target.loc[keep]
    filtered["rating"] = rating.loc[keep].astype("int8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(output_path, index=False)

    print(f"Было строк: {len(data)}; осталось: {len(filtered)}")
    print(pd.crosstab(filtered["rubrics"], filtered["rating"]))


if __name__ == "__main__":
    main()