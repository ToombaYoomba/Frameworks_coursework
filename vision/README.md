# Детекция тары

## Работа с итоговым архивом

Распакуйте drinking_waste.zip рядом с README.md, сохраняя пути. Папка vision/work будет содержать кадры R, H, N, S и разметку YOLO. Выполните `python vision/check.py` и `python vision/after.py`. Для обучения всех условий запустите `python vision/series.py` в окружении с CUDA. При наличии готовых данных повторная генерация не требуется.

## Воспроизведение с исходных файлов

Выполняйте команды из корня репозитория в виртуальном окружении. Для анализа и обучения установите PyTorch и torchvision под вашу платформу, затем выполните `python -m pip install -r vision/requirements.txt`. Для генерации дополнительно нужны Diffusers, Transformers, huggingface-hub, Accelerate и Safetensors. Для проверки синтетики установите OpenAI CLIP. Путь после `--raw` замените на каталог исходных изображений.

```bash
python vision/prepare.py --raw /path/to/drinking_waste/Images_of_Waste/YOLO_imgs
python vision/agreement.py boxes --a image/export_a.json --b image/export_b.json
python vision/eda.py
python vision/synth.py --per-fold 1050
python vision/quality.py
# После создания обеих серий в work/neural и work/images/S
python vision/screen.py
python vision/mix.py
python vision/check.py
python vision/after.py
python vision/train.py --smoke
python vision/train.py --fold 1 --variant 2 --lists-only
```

[Drinking Waste](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification) хранится отдельно. Результаты проверки и номера фолдов лежат в results/manifest.csv. В обучение попадают только строки ok. Не используйте все файлы work/images напрямую, там есть копии исключённых дублей. Похожие кадры R объединены по цепочкам 64-битного dHash с расстоянием Хэмминга до 4, стратификация по преобладающему классу. Это эвристика, которая может пропустить снимки одного предмета. В H один кадр взят из B, остальные из A. См. results/review.jpg и report.tex. Оригиналы сохранены.

Для переноса на GPU скопируйте vision с work/images, work/labels и results/manifest.csv. Списки путей пересоздаются при запуске. Параметры одного запуска серии:

```bash
python vision/train.py --fold 1 --variant 1 --model yolo26n.yaml --device 0 --epochs 20 --batch 32
```


Для сравнения фиксируйте метрики последней эпохи results.csv. Внешний фолд используется как val, поэтому выбирать best.pt по нему нельзя. Пробные запуски на CPU в итоговые таблицы не включаются. Для SciBox см. ../scibox/README.md. В этой рабочей копии все фотографии для загрузки собраны в work/scibox.
Для GPU дополнительно нужны work/quality.csv и results/mix.csv. Флаг --imgsz задаёт сторону входа (по умолчанию 416). В серии использованы одинаковые параметры всех 30 запусков.

## Синтез и контроль

На основе слайдов 7–9 лекции по синтезу используем программное наложение. Для этой части генеративная сеть не используется. OpenCV GrabCut строит маску по рамке исходного объекта. Для фона выбирается квадрат за пределами рамки другого кадра с одним размеченным объектом. После поворота и масштабирования вырезки скрипт добавляет мягкую тень и пересчитывает координаты по маске. Это синтез новой сцены методом Copy-Paste. В литературе его также относят к аугментациям, поэтому классификацию для лимита 25% следует сверить с преподавателем. Отдельных копий с одной только цветовой или геометрической коррекцией нет.

В каждом из пяти блоков используется свой seed (4201–4205), у GrabCut seed 42. Оба донора из одного фолда, из разных групп. В work/candidates.csv записаны имя файла, блок, seed, объект, фон, угол, размер и класс. В work/quality.csv добавлены решения по дублям, площади рамки и контрасту. Для визуальной отбраковки укажите по одному имени JPG сцены или донора объекта в results/rejected.txt и повторно выполните quality.py. Автоматический контроль не гарантирует корректность границ прозрачных бутылок.

## Генерация на RTX 4060 Ti

SDXL Turbo и детектор выполняют разные задачи. Предобученные SDXL Turbo, U²-NetP и CLIP используются для подготовки и фильтрации данных. Веса этих моделей не переносятся в детектор. Для экспериментов используется YOLO из конфигурации YAML с нуля.

Генерация выполняется из корня проекта в отдельном окружении Windows (Python 3.14, torch 2.11.0+cu128, torchvision 0.26.0+cu128, diffusers 0.43.0, transformers 5.22.2, huggingface-hub 2.4.0, OpenCV 5.1.0). Подготовьте [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) и [U²-NetP](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) в vision/u2netp.onnx (MD5 8e83ca70e441ab06c318d82300c84806). Команды для нового рабочего каталога:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('stabilityai/sdxl-turbo',revision='71153311d3dbb46851df1931d3ca6e939de83304',allow_patterns=['*.json','*.txt','*/*.fp16.safetensors','*.model'],local_dir='turbo')"
python vision/generate.py --count 24
python vision/generate.py --start 24 --count 4200
```

Перенесите JPG и log.csv из vision/work/neural на машину проверки. screen.py использует [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/32 на CPU, путь к локальным весам задаётся через --weights. Сравнение вырезки с описаниями шести категорий служит фильтром. Это не эталонная разметка. Файл results/neural.csv содержит запрос, seed, версию, параметры рамки, оценку и причину отбраковки каждого кандидата. Координаты x и y заданы от левого верхнего угла в пикселях. Для работы mix.py на второй машине нужен этот же CSV и сгенерированные фотографии.

mix.py формирует вложенные выборки для каждого фолда. Для 3710 сцен берутся 2800 нейросетевых и 910 Copy-Paste (24,53%). Для 150 сцен берутся 114 нейросетевых и 36 Copy-Paste (24%). Оба донора каждого наложения принадлежат обучающей части. В results/mix.csv буква N обозначает нейросетевые сцены, S — наложения. В train.py варианты 3–6 читают этот список. Номера вариантов см. в ../COURSEWORK.md. check.py проверяет списки всех 30 запусков, включая происхождение синтетики. Для SciBox см. ../scibox/README.md.

## Очередь на Windows

Скрипт `vision/start.ps1` регистрирует и запускает задание Windows WasteYOLO26 для однократного обучения. Команда из корня проекта `.venv\Scripts\python.exe vision\series.py`. Для интерактивного задания пользователь должен оставаться в системе. Не запускайте вторую копию одновременно. Запрашивается предотвращение автоматического сна на время работы процесса. При его завершении запрос снимается.

Порядок запуска по фолдам 1–5, внутри каждого варианты 1–6. Параметры серии — YOLO26n из YAML, pretrained=false, 20 эпох, batch 32, 416 пикселей, AdamW, lr0=0.001, seed 42. Такой бюджет выбран с учётом времени до сдачи. Лог очереди находится в vision/series_logs/progress.txt, отдельные журналы и сводки последней эпохи в той же папке. Контрольные точки и полные метрики лежат в vision/runs/fold{номер}_v{вариант}. При повторном запуске завершённые серии пропускаются, каталоги прерванных экспериментов защищены от перезаписи.
Сводка и кривые воспроизводятся командой `python vision/summarize.py` из журналов vision/results/training. Для интервалов используется scipy.stats.

## Проверка требований к оценке

- `python vision/features.py` извлекает признаки изображений на GPU, используя стандартные веса Inception из pytorch-fid 0.3.0. `python vision/fid.py` считает FID по пяти наборам и строит t-SNE. Файл work/features.npz передаётся между этапами.
- `python vision/robustness.py` требует всех 30 файлов vision/runs/fold{номер}_v{вариант}/weights/last.pt и конфигураций, подготовленных check.py на этой машине. Уровни гауссова шума 0, 15 и 30 по шкале 0–255. Скрипт пропускает готовые строки results/robustness.csv. Для новой серии сохраняйте старую таблицу отдельно. `python vision/noise_summary.py` проверяет 90 измерений и рассчитывает средние.
- `python vision/resources.py` обрабатывает results/trainlogs.zip (журналы консольного вывода всех запусков), исходные выгрузки и списки фолдов. ICC(A,1) считается для абсолютного согласия границ совпавших объектов. Файл results/annotation_time.csv содержит пропуски в исходных данных.
- `python vision/package_data.py` формирует архив для сдачи в vision/work/submission.

## Проверка на своей фотографии

В Linux из активированного окружения запустите `bash vision/check_photo.sh /путь/к/фото.jpg`. Без аргумента откроется окно Zenity. Скрипт использует веса пятого варианта первого фолда из `vision/work/predict/fold1_v5.pt` или `vision/runs/fold1_v5/weights/last.pt`. Результат сохраняется в `vision/work/predict`. Порог уверенности равен 0,25.

## Журналы

В опубликованных конфигурациях `training/*/args.yaml` пути приведены относительно корня проекта. Для повторного расчёта потребления памяти соберите файлы `fold*_v*.log` из `vision/series_logs` в локальный `vision/results/trainlogs.zip` без вложенных каталогов. Сводные значения уже сохранены в `results/resources.csv`.
