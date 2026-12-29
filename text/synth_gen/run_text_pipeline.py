import gc
import difflib
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "base_filtered.parquet"
TARGET_SIZE = 6500
SEED = 42
OUTPUT = ROOT / "data" / f"final_real_{TARGET_SIZE}.csv"
REPORT = ROOT / "output" / f"final_real_{TARGET_SIZE}_report.csv"
WORK = ROOT / "output" / f"final_text_{TARGET_SIZE}"
EVAL_SHARE = 0.20
BATCH_SIZE = 8
CHECKPOINT_SIZE = 40
GENERATION_VARIANTS = 6           # До шести попыток на отзыв выбранной выборки.
EXAMPLES_PER_PROMPT = 2

TRANSLATE_RU_EN = "Helsinki-NLP/opus-mt-ru-en"
TRANSLATE_EN_RU = "Helsinki-NLP/opus-mt-en-ru"
PARAPHRASE_MODEL = "cointegrated/rut5-base-paraphraser"
GENERATIVE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# По длине текста, в символах. Доли коротких и длинных ограничены сверху.
MIN_LENGTH = 10
SHORT_END = 79
NORMAL_END = 500
LONG_END = 800
SHORT_MAX_SHARE = 0.08
LONG_MAX_SHARE = 0.10

RUBRICS = [
    "Автосервис, автотехцентр",
    "Аптека",
    "Гостиница",
    "Музей",
    "Пункт выдачи",
]
RATINGS = [1, 2, 3, 4, 5]


def load_reviews(path):
    data = pd.read_parquet(path)
    required = {"source_id", "text", "rubrics", "rating"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"В исходном файле не хватает колонок: {sorted(missing)}")

    data = data.copy()
    data["source_id"] = data["source_id"].fillna("").astype(str).str.strip()
    if data["source_id"].eq("").any() or data["source_id"].duplicated().any():
        raise ValueError("source_id должен быть непустым и уникальным")

    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["rubrics"] = data["rubrics"].fillna("").astype(str).str.strip()
    ratings = pd.to_numeric(data["rating"], errors="coerce")
    if not ratings.isin(RATINGS).all():
        raise ValueError("Ожидались только целые оценки от 1 до 5")
    data["rating"] = ratings.astype(int)
    unexpected = sorted(set(data["rubrics"]) - set(RUBRICS))
    if unexpected:
        raise ValueError(f"Неожиданные рубрики: {unexpected}")

    # Убираем одинаковые тексты даже при разных source_id, чтобы не повторять отзыв.
    # Порядок при выборе одного из дублей фиксируется SEED.
    data = data.sample(frac=1, random_state=SEED)
    normalized = data["text"].str.casefold().str.replace(r"\s+", " ", regex=True)
    data = data.loc[~normalized.duplicated()].copy()
    data["_length"] = data["text"].str.len()
    data = data.loc[data["_length"].between(MIN_LENGTH, LONG_END)].copy()
    data["_length_group"] = np.select(
        [data["_length"] <= SHORT_END, data["_length"] <= NORMAL_END],
        ["short", "normal"],
        default="long",
    )
    return data


def equal_quotas(capacities, target, seed):
    """Выравнивание пар с перераспределением дефицита редких пар."""
    if sum(capacities.values()) < target:
        raise ValueError(
            f"Не хватает отзывов с заданной длиной и долями: "
            f"доступно {sum(capacities.values())}, нужно {target}"
        )
    quotas = {key: 0 for key in capacities}
    keys = list(capacities)
    np.random.default_rng(seed).shuffle(keys)
    remaining = target
    while remaining:
        active = [key for key in keys if quotas[key] < capacities[key]]
        step = max(1, remaining // len(active))
        for key in active:
            taken = min(step, capacities[key] - quotas[key], remaining)
            quotas[key] += taken
            remaining -= taken
            if remaining == 0:
                break
    return quotas


def pick_group(group, quota, short_limit, long_limit, rng):
    pools = {
        length: group.loc[group["_length_group"].eq(length)]
        for length in ("short", "normal", "long")
    }
    # Сначала берём небольшую долю коротких и длинных, затем обычные тексты.
    numbers = {
        "short": min(len(pools["short"]), short_limit, math.ceil(quota * SHORT_MAX_SHARE)),
        "long": min(len(pools["long"]), long_limit, math.ceil(quota * LONG_MAX_SHARE)),
    }
    numbers["normal"] = min(len(pools["normal"]), quota - numbers["short"] - numbers["long"])

    # Если обычных текстов в редкой паре мало, пополняем её в пределах общих
    # ограничений по количеству коротких и длинных отзывов на пару.
    missing = quota - sum(numbers.values())
    for length, limit in (("normal", len(pools["normal"])),
                          ("long", long_limit), ("short", short_limit)):
        extra = min(missing, len(pools[length]) - numbers[length], limit - numbers[length])
        numbers[length] += extra
        missing -= extra
    if missing:
        raise RuntimeError("Ошибка расчёта квот для рубрики и оценки")

    parts = []
    for length in ("short", "normal", "long"):
        if numbers[length]:
            random_state = int(rng.integers(0, 2**32 - 1))
            parts.append(pools[length].sample(n=numbers[length], random_state=random_state))
    return pd.concat(parts) if parts else group.iloc[:0]


def select_reviews(data, target=TARGET_SIZE, seed=SEED):
    if target < 1:
        raise ValueError("TARGET_SIZE должен быть положительным")
    pairs = [(rubric, rating) for rubric in RUBRICS for rating in RATINGS]
    groups = {(rubric, rating): group for (rubric, rating), group
              in data.groupby(["rubrics", "rating"])}
    empty = data.iloc[:0]
    short_limit = math.floor(target * SHORT_MAX_SHARE / len(pairs))
    long_limit = math.floor(target * LONG_MAX_SHARE / len(pairs))
    if short_limit < 1 or long_limit < 1:
        raise ValueError("TARGET_SIZE слишком мал для заданного числа пар")

    capacities = {}
    for pair in pairs:
        counts = groups.get(pair, empty)["_length_group"].value_counts()
        capacities[pair] = (
            counts.get("normal", 0)
            + min(counts.get("short", 0), short_limit)
            + min(counts.get("long", 0), long_limit)
        )
    quotas = equal_quotas(capacities, target, seed)
    rng = np.random.default_rng(seed)
    parts = []
    report_rows = []
    for pair in pairs:
        group = groups.get(pair, empty)
        chosen = pick_group(group, quotas[pair], short_limit, long_limit, rng)
        parts.append(chosen)
        counts = chosen["_length_group"].value_counts()
        report_rows.append({
            "rubrics": pair[0], "rating": pair[1],
            "available_after_filters": len(group),
            "selected": len(chosen),
            "short_10_79": counts.get("short", 0),
            "normal_80_500": counts.get("normal", 0),
            "long_501_800": counts.get("long", 0),
        })

    selected = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    assert len(selected) == target
    assert selected["source_id"].is_unique
    assert selected["_length_group"].eq("short").sum() <= target * SHORT_MAX_SHARE
    assert selected["_length_group"].eq("long").sum() <= target * LONG_MAX_SHARE
    report = pd.DataFrame(report_rows)
    selected = selected.drop(columns=["_length", "_length_group"])
    return selected, report


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        data.to_csv(file, index=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def normalized(value):
    return " ".join(str(value).casefold().split())


def read_csv(path):
    return pd.read_csv(path, dtype=str).fillna("")


def prepare_real():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Не найден файл: {INPUT}")
    base = load_reviews(INPUT)
    if OUTPUT.exists():
        selected = read_csv(OUTPUT)
        if len(selected) != TARGET_SIZE or selected["source_id"].duplicated().any():
            raise RuntimeError(f"Уже существующий {OUTPUT} имеет неверный размер или повторяет source_id")
        lookup = base.set_index("source_id")
        if not selected["source_id"].isin(lookup.index).all():
            raise RuntimeError("В выбранных отзывах есть source_id вне base_filtered.parquet")
        original = lookup.loc[selected["source_id"]]
        for column in ("text", "rubrics", "rating"):
            if [normalized(x) for x in selected[column]] != [normalized(x) for x in original[column]]:
                raise RuntimeError(f"Выборка {OUTPUT} не соответствует исходнику: {column}")
    else:
        selected, report = select_reviews(base, target=TARGET_SIZE)
        atomic_csv(selected, OUTPUT)
        atomic_csv(report, REPORT)
    if not selected["text"].str.len().between(MIN_LENGTH, LONG_END).all():
        raise RuntimeError("В выбранной выборке есть отзывы вне допустимой длины")

    train_path = WORK / "real_train.csv"
    eval_path = WORK / "real_eval.csv"
    if train_path.exists() != eval_path.exists():
        raise RuntimeError("Сохранено только одно разбиение real_train/real_eval")
    if train_path.exists():
        train, evaluation = read_csv(train_path), read_csv(eval_path)
    else:
        rng = np.random.default_rng(SEED)
        training_parts, evaluation_parts = [], []
        for _, group in selected.groupby(["rubrics", "rating"], sort=True):
            shuffled = group.sample(frac=1, random_state=int(rng.integers(0, 2**32 - 1)))
            evaluation_count = min(len(group) - 1, round(len(group) * EVAL_SHARE))
            evaluation_parts.append(shuffled.head(evaluation_count))
            training_parts.append(shuffled.iloc[evaluation_count:])
        train = pd.concat(training_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
        evaluation = pd.concat(evaluation_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
        atomic_csv(train, train_path)
        atomic_csv(evaluation, eval_path)
    combined = pd.concat([train, evaluation])
    if (len(combined) != len(selected)
            or combined["source_id"].duplicated().any()
            or set(combined["source_id"]) != set(selected["source_id"])):
        raise RuntimeError("Сохранённое разбиение не соответствует выбранным отзывам")
    return base, selected, train, evaluation


def settings_guard():
    settings = {
        "pipeline_version": 4,  # Генерация по дефицитам пар с контекстом из всех 6500.
        "base_sha256": sha256_file(INPUT),
        "selected_sha256": sha256_file(OUTPUT),
        "train_sha256": sha256_file(WORK / "real_train.csv"),
        "eval_sha256": sha256_file(WORK / "real_eval.csv"),
        "target": TARGET_SIZE, "seed": SEED, "eval_share": EVAL_SHARE,
        "lengths": [MIN_LENGTH, SHORT_END, NORMAL_END, LONG_END],
        "short_share": SHORT_MAX_SHARE, "long_share": LONG_MAX_SHARE,
        "batch_size": BATCH_SIZE, "checkpoint_size": CHECKPOINT_SIZE,
        "generation_variants": GENERATION_VARIANTS,
        "examples_per_prompt": EXAMPLES_PER_PROMPT,
        "models": [TRANSLATE_RU_EN, TRANSLATE_EN_RU, PARAPHRASE_MODEL, GENERATIVE_MODEL],
    }
    path = WORK / "settings.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        old_version = previous.pop("pipeline_version", None)
        if old_version == 3:
            previous.pop("reserve_share", None)  # Неиспользуемый параметр прежней версии.
        compatible = previous == {key: value for key, value in settings.items()
                                  if key != "pipeline_version"}
        if compatible and old_version == 3 and not list(WORK.glob("generation_*.csv")):
            atomic_json(settings, path)
        elif not compatible or old_version != settings["pipeline_version"]:
            raise RuntimeError(
                f"Параметры запуска изменились. Если {WORK} создан старой версией "
                "скрипта, сначала перенесите эту папку целиком в archive; затем запустите заново."
            )
    else:
        if any(WORK.glob("*_part_*.csv")) or any(WORK.glob("*_candidates.csv")):
            raise RuntimeError("Найдены результаты без settings.json")
        atomic_json(settings, path)


def quality_status(source, result, method):
    result = result.strip()
    if not result:
        return "empty"
    if normalized(result) == normalized(source):
        return "unchanged"
    if method == "generation":
        if not 30 <= len(result) <= 500:
            return "length_changed"
        letters = re.findall(r"[А-Яа-яЁёA-Za-z]", result)
        cyrillic = re.findall(r"[А-Яа-яЁё]", result)
        if not letters or len(cyrillic) / len(letters) < 0.75:
            return "language"
        if re.search(r"\d", result):
            return "numbers_added"
        return "candidate"
    if len(result) < 10 or len(result) > 800:
        return "length_changed"
    if not 0.35 <= len(result) / len(source) <= 2.0:
        return "length_changed"
    if sorted(re.findall(r"\d+", source)) != sorted(re.findall(r"\d+", result)):
        return "numbers_changed"
    return "candidate"


def load_seq2seq(name, device, paraphrase=False):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5Tokenizer
    from transformers import logging as transformers_logging
    transformers_logging.set_verbosity_error()
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    tokenizer = T5Tokenizer.from_pretrained(name) if paraphrase else AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    return tokenizer, model


def seq2seq_decode(texts, tokenizer, model, device, torch, max_output=256, paraphrase=False):
    output = [""] * len(texts)
    eligible = []
    for i, value in enumerate(texts):
        if value.strip() and len(tokenizer(value, truncation=False)["input_ids"]) <= 512:
            eligible.append(i)
    with torch.inference_mode():
        for start in range(0, len(eligible), BATCH_SIZE):
            indices = eligible[start:start + BATCH_SIZE]
            batch = tokenizer([texts[i] for i in indices], padding=True, return_tensors="pt").to(device)
            limit = max_output
            extra = {}
            if paraphrase:
                limit = min(512, int(batch["input_ids"].shape[1] * 1.5 + 10))
                extra["encoder_no_repeat_ngram_size"] = 4
            decoded = model.generate(**batch, max_length=limit, num_beams=4,
                                     do_sample=False, **extra)
            for i, value in zip(indices, tokenizer.batch_decode(decoded, skip_special_tokens=True)):
                output[i] = value.strip()
    return output


def load_causal(device, torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(GENERATIVE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        GENERATIVE_MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    return tokenizer, model


def generate_review(row, tokenizer, model, device, torch, examples_by_pair):
    variant = int(row["variant"])
    digest = hashlib.sha256(f"{SEED}|{row['source_id']}|{variant}".encode()).digest()
    length = "60–130" if variant % 2 else "130–240"
    pair = (row["rubrics"], str(row["rating"]))
    available = [(source_id, text) for source_id, text in examples_by_pair[pair]
                 if source_id != row["source_id"]]
    if not available:
        available = examples_by_pair[pair]
    rng = np.random.default_rng(int.from_bytes(digest[12:20], "big"))
    chosen = rng.choice(len(available), size=min(EXAMPLES_PER_PROMPT, len(available)), replace=False)
    samples = [available[int(i)][1][:350] for i in chosen]
    examples = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(samples))
    prompt = (
        f"Ниже примеры настоящих отзывов для пары: рубрика «{row['rubrics']}», "
        f"рейтинг {row['rating']} из 5.\n{examples}\n"
        f"Напиши ОДИН НОВЫЙ самостоятельный отзыв по той же паре. "
        f"Длина: {length} символов. "
        "Учитывай смысл оценки: 1 — резко отрицательно, 2 — скорее плохо, "
        "3 — смешанные впечатления, 4 — хорошо с мелким замечанием, 5 — очень хорошо. "
        "Пиши от первого лица, как обычный посетитель, с конкретным бытовым впечатлением. "
        "Используй примеры как ориентир по жанру, не копируй их фразы и факты. "
        "Не упоминай звёзды, оценку цифрой, адрес, имя, цену или название. "
        "Не добавляй пояснений, заголовка и кавычек; выведи только отзыв."
    )
    messages = [{"role": "system", "content": "Ты пишешь разнообразные реалистичные отзывы для учебного датасета."},
                {"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_tensors="pt").to(device)
    for attempt in range(2):
        torch.manual_seed((int.from_bytes(digest[4:12], "big") + attempt) % 2**64)
        with torch.inference_mode():
            generated = model.generate(
                encoded, max_new_tokens=160, do_sample=True, temperature=0.85,
                top_p=0.9, pad_token_id=tokenizer.eos_token_id,
            )
        result = tokenizer.decode(generated[0][encoded.shape[1]:], skip_special_tokens=True).strip()
        result = re.sub(r"^(?:Отзыв\s*[:：]\s*)", "", result, flags=re.IGNORECASE).strip('«»" \n')
        too_similar = any(difflib.SequenceMatcher(None, normalized(result), normalized(x)).ratio() > 0.88
                          for x in samples)
        if quality_status(row["text"], result, "generation") == "candidate" and not too_similar:
            return result
    return result


def source_tasks(pool, stage, pair_targets=None):
    sources = pool.sample(frac=1, random_state=SEED + {"backtranslation": 1,
                                                       "paraphrase": 2, "generation": 3}[stage]).copy()
    if stage == "generation":
        sources = sources.loc[[pair_targets.get((rubric, str(rating)), 0) > 0
                               for rubric, rating in zip(sources["rubrics"], sources["rating"])]]
        variants = []
        for variant in range(1, GENERATION_VARIANTS + 1):
            part = sources.copy()
            part["variant"] = variant
            variants.append(part)
        sources = pd.concat(variants, ignore_index=True)
    else:
        sources["variant"] = 1
    sources["task_id"] = sources["source_id"].astype(str) + "_" + sources["variant"].astype(str)
    return sources.reset_index(drop=True)


def generate_part(chunk, stage, generator, device, torch, examples_by_pair=None):
    if stage == "backtranslation":
        (tok_en, mod_en), (tok_ru, mod_ru) = generator
        english = seq2seq_decode(chunk["text"].tolist(), tok_en, mod_en, device, torch)
        synthetic = seq2seq_decode(english, tok_ru, mod_ru, device, torch)
    elif stage == "paraphrase":
        tokenizer, model = generator
        synthetic = seq2seq_decode(chunk["text"].tolist(), tokenizer, model,
                                   device, torch, max_output=512, paraphrase=True)
    else:
        tokenizer, model = generator
        synthetic = [generate_review(row, tokenizer, model, device, torch, examples_by_pair)
                     for _, row in chunk.iterrows()]
    result = pd.DataFrame({
        "task_id": chunk["task_id"].tolist(), "source_id": chunk["source_id"].tolist(),
        "source_text": chunk["text"].tolist(), "synthetic_text": synthetic,
        "rating": chunk["rating"].tolist(), "rubrics": chunk["rubrics"].tolist(),
        "method": stage, "model": (
            f"{TRANSLATE_RU_EN} + {TRANSLATE_EN_RU}" if stage == "backtranslation"
            else PARAPHRASE_MODEL if stage == "paraphrase" else GENERATIVE_MODEL
        ),
    })
    result["status"] = [quality_status(a, b, stage)
                        for a, b in zip(result["source_text"], result["synthetic_text"])]
    return result


def load_generator(stage):
    import torch
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{stage}: устройство {device}", flush=True)
    if stage == "backtranslation":
        generator = (load_seq2seq(TRANSLATE_RU_EN, device),
                     load_seq2seq(TRANSLATE_EN_RU, device))
    elif stage == "paraphrase":
        generator = load_seq2seq(PARAPHRASE_MODEL, device, paraphrase=True)
    else:
        generator = load_causal(device, torch)
    return generator, device, torch


def write_remaining(stage, pool, accepted):
    """Источники без выбранной синтетики переходят в следующий метод."""
    path = WORK / f"remaining_after_{stage}.csv"
    remaining = pool.loc[~pool["source_id"].isin(accepted["source_id"])].copy()
    if path.exists():
        saved = read_csv(path)
        for column in ("source_id", "text", "rating", "rubrics"):
            if saved[column].astype(str).tolist() != remaining[column].astype(str).tolist():
                raise RuntimeError(f"Остаток предыдущего этапа изменился: {path}")
    else:
        atomic_csv(remaining, path)
    return remaining


def run_stage(stage, pool, goal, seen, examples_by_pair=None, pair_targets=None):
    tasks = source_tasks(pool, stage, pair_targets)
    pair_counts = {pair: 0 for pair in pair_targets} if pair_targets is not None else None
    final = WORK / f"{stage}_candidates.csv"
    if final.exists():
        saved = read_csv(final)
        if len(saved) > goal or not saved["source_id"].isin(pool["source_id"]).all():
            raise RuntimeError(f"Неверный размер/источники готового этапа: {final}")
        if stage != "generation" and saved["source_id"].duplicated().any():
            raise RuntimeError(f"Повтор источника в этапе: {final}")
        if pair_counts is not None:
            counts = saved.groupby(["rubrics", "rating"]).size().to_dict()
            if counts != {pair: count for pair, count in pair_targets.items() if count}:
                raise RuntimeError(f"Неверные квоты рубрик и рейтингов: {final}")
        if len(saved) < goal:
            last_start = ((len(tasks) - 1) // CHECKPOINT_SIZE) * CHECKPOINT_SIZE
            if not (WORK / f"{stage}_part_{last_start:06d}.csv").exists():
                raise RuntimeError(f"Неполный этап без последних checkpoint: {final}")
        if saved["synthetic_text"].map(normalized).isin(seen).any():
            raise RuntimeError(f"Найдены дубликаты в готовом этапе: {final}")
        # Результаты ранней версии могли содержать служебную колонку.
        if "review_status" in saved.columns:
            saved = saved.drop(columns="review_status")
            atomic_csv(saved, final)
        seen.update(saved["synthetic_text"].map(normalized))
        print(f"{stage}: уже готово {len(saved)}/{goal}", flush=True)
        return saved, write_remaining(stage, pool, saved) if stage != "generation" else None

    created = candidates = processed = 0
    part_paths = []
    generator = device = torch = None
    try:
        for start in range(0, len(tasks), CHECKPOINT_SIZE):
            if candidates >= goal:
                break
            chunk = tasks.iloc[start:start + CHECKPOINT_SIZE]
            path = WORK / f"{stage}_part_{start:06d}.csv"
            if path.exists():
                part = read_csv(path)
                if len(part) != len(chunk) or part["task_id"].tolist() != chunk["task_id"].tolist():
                    raise RuntimeError(f"Повреждён checkpoint: {path}")
                for _, row in part.loc[part["status"].eq("candidate")].iterrows():
                    if pair_counts is not None:
                        pair = (row["rubrics"], str(row["rating"]))
                        pair_counts[pair] += 1
                        if pair_counts[pair] > pair_targets[pair]:
                            raise RuntimeError(f"Превышена квота в checkpoint: {path}")
                    value = row["synthetic_text"]
                    key = normalized(value)
                    if key in seen:
                        raise RuntimeError(f"Повтор в checkpoint: {path}")
                    seen.add(key)
            else:
                if (WORK / f"{stage}_part_{start + CHECKPOINT_SIZE:06d}.csv").exists():
                    raise RuntimeError(f"Пропущен checkpoint перед {path}")
                if generator is None:
                    generator, device, torch = load_generator(stage)
                if pair_counts is not None:
                    planned = pair_counts.copy()
                    eligible = []
                    for i, row in chunk.iterrows():
                        pair = (row["rubrics"], str(row["rating"]))
                        if planned[pair] < pair_targets[pair]:
                            eligible.append(i)
                            planned[pair] += 1
                    skipped = chunk.drop(index=eligible)
                    if eligible:
                        part = generate_part(chunk.loc[eligible], stage, generator,
                                             device, torch, examples_by_pair)
                    else:
                        part = pd.DataFrame(columns=["task_id", "source_id", "source_text",
                                                     "synthetic_text", "rating", "rubrics",
                                                     "method", "model", "status"])
                    if not skipped.empty:
                        skipped_part = pd.DataFrame({
                            "task_id": skipped["task_id"], "source_id": skipped["source_id"],
                            "source_text": skipped["text"], "synthetic_text": "",
                            "rating": skipped["rating"], "rubrics": skipped["rubrics"],
                            "method": stage, "model": GENERATIVE_MODEL, "status": "quota_filled",
                        })
                        part = pd.concat([part, skipped_part], ignore_index=True)
                    part = part.set_index("task_id").loc[chunk["task_id"]].reset_index()
                else:
                    part = generate_part(chunk, stage, generator, device, torch)
                for i in part.index[part["status"].eq("candidate")]:
                    if pair_counts is not None:
                        pair = (part.at[i, "rubrics"], str(part.at[i, "rating"]))
                        if pair_counts[pair] >= pair_targets[pair]:
                            part.at[i, "status"] = "quota_filled"
                            continue
                    key = normalized(part.at[i, "synthetic_text"])
                    if key in seen:
                        part.at[i, "status"] = "duplicate"
                    else:
                        seen.add(key)
                        if pair_counts is not None:
                            pair_counts[pair] += 1
                atomic_csv(part, path)
            candidates += int(part["status"].eq("candidate").sum())
            created += int(part["synthetic_text"].ne("").sum())
            processed += len(part)
            part_paths.append(path)
            print(f"{stage}: взято {processed}/{len(tasks)} | сгенерировано {created} | "
                  f"кандидатов {candidates}/{goal}", flush=True)
    finally:
        if generator is not None:
            # Удаляем все ссылки перед загрузкой следующей модели.
            generator = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not part_paths:
        raise RuntimeError(f"Не найдено ни одной партии для {stage}")
    complete = pd.concat([read_csv(path) for path in part_paths], ignore_index=True)
    accepted = complete.loc[complete["status"].eq("candidate")].head(goal).copy()
    atomic_csv(accepted, final)
    if len(accepted) < goal:
        print(f"{stage}: недобор {goal - len(accepted)}", flush=True)
    return accepted, write_remaining(stage, pool, accepted) if stage != "generation" else None


def main():
    if BATCH_SIZE < 1 or CHECKPOINT_SIZE < 1:
        raise ValueError("BATCH_SIZE и CHECKPOINT_SIZE должны быть положительными")
    base, selected, train, evaluation = prepare_real()
    settings_guard()
    output = WORK / "synthetic_candidates.csv"
    if output.exists():
        previous = read_csv(output)
        if len(previous) != TARGET_SIZE or "review_status" in previous.columns:
            output.unlink()  # Итог старой версии пересоберётся из готовых этапов.
    print(f"Реальных: {len(selected)}; обучение: {len(train)}; оценка: {len(evaluation)}", flush=True)
    seen = {normalized(text) for text in base["text"]}
    del base
    first_goal = math.ceil(TARGET_SIZE / 3)
    back, remaining_after_back = run_stage("backtranslation", train, first_goal, seen)
    para, remaining_after_para = run_stage("paraphrase", remaining_after_back, first_goal, seen)
    remaining = TARGET_SIZE - len(back) - len(para)
    selected_pairs = selected.groupby(["rubrics", "rating"]).size().to_dict()
    existing = pd.concat([back, para]).copy()
    existing["rating"] = existing["rating"].astype(str)
    existing_pairs = existing.groupby(["rubrics", "rating"]).size().to_dict()
    pair_targets = {(rubric, str(rating)): count - existing_pairs.get((rubric, str(rating)), 0)
                    for (rubric, rating), count in selected_pairs.items()}
    if any(count < 0 for count in pair_targets.values()) or sum(pair_targets.values()) != remaining:
        raise RuntimeError("Неверно рассчитаны остатки по сочетаниям рубрики и рейтинга")
    examples_by_pair = {(rubric, str(rating)): list(zip(group["source_id"], group["text"]))
                        for (rubric, rating), group in selected.groupby(["rubrics", "rating"])}
    generated, _ = run_stage("generation", selected, remaining, seen,
                             examples_by_pair=examples_by_pair, pair_targets=pair_targets)
    result = pd.concat([back, para, generated], ignore_index=True)
    if result["synthetic_text"].map(normalized).duplicated().any():
        raise RuntimeError("В итоговой синтетике обнаружен дубликат")
    if len(result) != TARGET_SIZE:
        raise RuntimeError(f"Не хватило {TARGET_SIZE - len(result)} кандидатов; проверьте контрольные точки")
    actual_pairs = result.assign(rating=result["rating"].astype(str)).groupby(
        ["rubrics", "rating"]).size().to_dict()
    expected_pairs = {(rubric, str(rating)): count for (rubric, rating), count
                      in selected_pairs.items()}
    if actual_pairs != expected_pairs:
        raise RuntimeError("Итоговые количества по рубрикам и рейтингам не совпали с выборкой")
    atomic_csv(result, output)
    print(f"Готово: {len(result)}/{TARGET_SIZE} кандидатов; {output}", flush=True)


if __name__ == "__main__":
    main()
