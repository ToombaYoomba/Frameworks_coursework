#!/bin/bash
set -eu
dir="$(cd "$(dirname "$0")" && pwd)"
photo="${1:-}"
if [[ -z "$photo" ]]; then
    photo="$(zenity --file-selection --title='Выберите фотографию для YOLO26n' --file-filter='Фото | *.jpg *.jpeg *.png *.webp *.JPG *.JPEG *.PNG *.WEBP' --file-filter='Все файлы | *')" || exit 0
fi
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -x "$HOME/kursovaya/.venv/bin/python" ]]; then
    python_bin="$HOME/kursovaya/.venv/bin/python"
fi
mkdir -p "$dir/work/predict"
"$python_bin" - "$dir/work/predict" "$photo" <<'PY'
from pathlib import Path
import sys, tempfile, subprocess
from PIL import Image, ImageOps
from ultralytics import YOLO
folder = Path(sys.argv[1])
try:
    with Image.open(sys.argv[2]) as photo:
        frame = ImageOps.exif_transpose(photo).convert("RGB")
except OSError as err:
    sys.exit(f"Не удалось открыть фото. {err}")
weights = folder / "fold1_v5.pt"
if not weights.exists():
    weights = folder.parents[1] / "runs/fold1_v5/weights/last.pt"
if not weights.is_file():
    sys.exit(f"Нет весов. Обучите вариант 5 первого фолда или поместите веса в {folder / 'fold1_v5.pt'}")
model = YOLO(weights)
result = model.predict(frame, device="cpu", imgsz=416, conf=0.25, verbose=False)[0]
for box in result.boxes:
    print(result.names[int(box.cls.item())], f"{box.conf.item():.1%}")
if not len(result.boxes):
    print("При пороге 25% объектов не найдено.")
    diagnostic = model.predict(frame, device="cpu", imgsz=416, conf=0.001, verbose=False)[0]
    if len(diagnostic.boxes):
        top = max(diagnostic.boxes, key=lambda b: b.conf.item())
        print("Самая уверенная гипотеза ниже порога:", diagnostic.names[int(top.cls.item())],
              f"{top.conf.item():.1%}. Рамка не засчитана.")
        diagnostic.boxes = diagnostic.boxes[diagnostic.boxes.conf.argmax().item()]
        with tempfile.NamedTemporaryFile(dir=folder, prefix="below_threshold_", suffix=".jpg", delete=False) as preview:
            diagnostic.save(filename=preview.name, line_width=1)
            print("Отдельный снимок с неподтверждённой рамкой:", preview.name)
with tempfile.NamedTemporaryFile(dir=folder, prefix="result_", suffix=".jpg", delete=False) as f:
    result.save(filename=f.name)
    print("Результат сохранён в", f.name, flush=True)
subprocess.run(["xdg-open", f.name], check=False)
PY
