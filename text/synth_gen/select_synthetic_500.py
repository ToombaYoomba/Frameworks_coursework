"""Выбрать 500 синтетических отзывов: по 20 для каждой пары рубрика × рейтинг.

Положить в корень проекта рядом с run_text_pipeline.py и запустить из Git Bash:
    ./.venv/Scripts/python.exe select_synthetic_500.py

Скрипт выбирает кандидатов детерминированно. Он не оценивает смысл отзыва:
получившуюся выборку нужно отдельно проверить вручную перед обучением.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "output" / "final_text_6500" / "synthetic_candidates.csv"
OUTPUT = ROOT / "output" / "final_text_6500" / "synthetic_balanced_500.csv"
REPORT = ROOT / "output" / "final_text_6500" / "synthetic_balanced_500_report.csv"
SEED = 42
PER_PAIR = 20
RUBRICS = [
    "Автосервис, автотехцентр", "Аптека", "Гостиница", "Музей", "Пункт выдачи",
]
RATINGS = [1, 2, 3, 4, 5]
METHODS = ["backtranslation", "paraphrase", "generation"]
ARTIFACT = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|"
                      r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z]+);", re.IGNORECASE)


def normalized(values):
    return values.fillna("").astype(str).str.strip().str.casefold().str.replace(
        r"\s+", " ", regex=True
    )


def load_candidates(path):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден исходный файл: {path}")
    data = pd.read_csv(path, dtype=str).fillna("")
    required = {"task_id", "source_id", "synthetic_text", "rubrics", "rating", "method", "status"}
    if not required.issubset(data.columns):
        raise ValueError(f"В файле нет колонок: {sorted(required - set(data.columns))}")
    if not data["method"].isin(METHODS).all():
        raise ValueError("В исходном файле есть неизвестный метод генерации")
    if not data["rubrics"].isin(RUBRICS).all() or not data["rating"].isin(
            [str(value) for value in RATINGS]).all():
        raise ValueError("Неизвестная рубрика или рейтинг вне 1–5")
    if data["task_id"].eq("").any() or data["source_id"].eq("").any():
        raise ValueError("Пустые task_id или source_id")
    data["selection_id"] = data["method"] + "|" + data["task_id"]
    if data["selection_id"].duplicated().any():
        raise ValueError("Повтор метода и task_id в исходном файле")
    data["_normalized"] = normalized(data["synthetic_text"])
    return data


def select_candidates(data, per_pair=PER_PAIR, seed=SEED):
    if per_pair < 1:
        raise ValueError("PER_PAIR должен быть положительным")
    eligible = data.loc[
        data["status"].eq("candidate")
        & data["_normalized"].ne("")
        & ~data["synthetic_text"].str.contains(ARTIFACT, na=False)
    ].drop_duplicates("_normalized").copy()
    rng = np.random.default_rng(seed)
    chosen_indices = []
    used_sources = set()
    report_rows = []

    for pair_index, (rubric, rating) in enumerate(
            (rubric, rating) for rubric in RUBRICS for rating in RATINGS):
        group = eligible.loc[eligible["rubrics"].eq(rubric)
                             & eligible["rating"].eq(str(rating))]
        pools = {}
        for method in METHODS:
            method_group = group.loc[group["method"].eq(method)]
            pools[method] = method_group.sample(
                frac=1, random_state=int(rng.integers(0, 2**32 - 1))
            ).index.tolist()
        positions = {method: 0 for method in METHODS}
        method_order = METHODS[pair_index % len(METHODS):] + METHODS[:pair_index % len(METHODS)]
        selected_here = []
        while len(selected_here) < per_pair:
            progress = False
            for method in method_order:
                while positions[method] < len(pools[method]):
                    index = pools[method][positions[method]]
                    positions[method] += 1
                    source_id = eligible.at[index, "source_id"]
                    if source_id in used_sources:
                        continue
                    selected_here.append(index)
                    used_sources.add(source_id)
                    progress = True
                    break
                if len(selected_here) == per_pair:
                    break
            if not progress:
                raise ValueError(
                    f"Для пары «{rubric} × {rating}» удалось выбрать только "
                    f"{len(selected_here)} из {per_pair} отзывов с разными source_id"
                )

        chosen_indices.extend(selected_here)
        chosen_methods = eligible.loc[selected_here, "method"].value_counts()
        report_rows.append({
            "rubrics": rubric, "rating": rating, "available_after_filters": len(group),
            "selected": len(selected_here),
            **{f"selected_{method}": int(chosen_methods.get(method, 0)) for method in METHODS},
        })

    selected = eligible.loc[chosen_indices].drop(columns="_normalized").reset_index(drop=True)
    report = pd.DataFrame(report_rows)
    if (len(selected) != len(RUBRICS) * len(RATINGS) * per_pair
            or selected["source_id"].duplicated().any()
            or selected["selection_id"].duplicated().any()):
        raise RuntimeError("Ошибка отбора: неверный размер или повтор идентификатора")
    counts = selected.groupby(["rubrics", "rating"]).size()
    if len(counts) != 25 or not counts.eq(per_pair).all():
        raise RuntimeError("Ошибка отбора: квоты по парам не соблюдены")
    return selected, report


def save_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        if old.columns.tolist() != data.columns.tolist() or not old.equals(data.astype(str)):
            raise FileExistsError(f"Уже есть отличающийся файл: {path}. Переместите старый файл.")
        print(f"Проверен существующий файл: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        data.to_csv(file, index=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def main():
    data = load_candidates(INPUT)
    selected, report = select_candidates(data)
    save_csv(selected, OUTPUT)
    save_csv(report, REPORT)
    print(f"Выбрано {len(selected)} отзывов: {PER_PAIR} для каждой из 25 пар")
    print("По методам:", selected["method"].value_counts().to_dict())
    print(f"Выборка: {OUTPUT}\nОтчёт: {REPORT}")
    print("Это автоматический отбор; проверьте тексты и метки перед обучением.")


if __name__ == "__main__":
    main()
