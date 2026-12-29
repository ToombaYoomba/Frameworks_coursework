#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PROJECT_ROOT="$(cd ../.. && pwd)"
PYTHON="$PROJECT_ROOT/.venv/Scripts/python.exe"
if [[ ! -f "$PYTHON" ]]; then
  echo "Не найден $PYTHON; запускайте из проекта с настроенным .venv" >&2
  exit 1
fi

for path in \
  ../source/final_real_6500.csv \
  ../source/external_validation_1300.csv \
  ../manual_work/reviews_natural.csv \
  ../synth_gen/final_text_6500/synthetic_balanced_500.csv \
  ../synth_gen/final_text_6500/synthetic_candidates.csv \
  train_baseline_text.py \
  train_enriched_common.py; do
  if [[ ! -f "$path" ]]; then
    echo "Не найден файл: $path" >&2
    exit 1
  fi
done

for script in \
  train_manual.py \
  train_synthetic_500.py \
  train_joint_500.py \
  train_synthetic_full.py \
  train_full_set.py; do
  echo
  echo "=== $script ==="
  "$PYTHON" "$script"
done

if [[ -f baseline_text_6500/run_manifest.json ]]; then
  "$PYTHON" train_enriched_common.py --summarize
else
  echo "Для общей таблицы шести вариантов сначала запустите train_baseline_text.py"
fi

echo
echo "Готово: результаты пяти вариантов в text/models/experiments_text_6500/"
