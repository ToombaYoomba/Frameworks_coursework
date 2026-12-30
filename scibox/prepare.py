"""Build Label Studio imports without user IDs from the original server."""
import argparse
import csv
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def reviews():
    tasks = {}
    for number in (1, 2):
        with (ROOT / f'text/manual_work/reviews_pilot_{number}.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                data = {k: row[k] for k in ('review_id', 'name_ru', 'text')}
                task = tasks.setdefault(data['review_id'], dict(data=data, annotations=[]))
                if data != task['data'] or len(task['annotations']) != number - 1:
                    raise ValueError(data['review_id'])
                result = [dict(from_name=k, to_name='review', type='choices',
                               value=dict(choices=[row['predicted_' + k]]))
                          for k in ('rating', 'rubric') if row['predicted_' + k]]
                task['annotations'].append(dict(result=result))
    return list(tasks.values())


def photos(upload):
    paths = {p.name: p.relative_to(ROOT / 'image/selected').as_posix()
             for p in (ROOT / 'image/selected').glob('*/*.jpg')}
    urls = {}
    for item in json.loads(upload.read_text()):
        url = item['data']['image']
        file = Path(unquote(urlsplit(url).path)).name
        matches = [name for name in paths if file == name or file.endswith('-' + name)]
        if len(matches) != 1 or matches[0] in urls:
            raise ValueError(f'Неоднозначное имя или повтор файла {file}')
        urls[matches[0]] = url
    if urls.keys() != paths.keys():
        raise ValueError(f'Не хватает файлов {paths.keys() - urls.keys()}')
    tasks = {path: dict(data=dict(file=path, image=urls[name]), annotations=[])
             for name, path in paths.items()}
    for letter in 'ab':
        for item in json.loads((ROOT / f'image/export_{letter}.json').read_text()):
            result = item['annotations'][0]['result']
            tasks[item['data']['file']]['annotations'].append(dict(result=result))
    return [tasks[k] for k in sorted(tasks)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uploaded', type=Path, help='JSON export of uploaded photos')
    args = parser.parse_args()
    tasks, name, count = (photos(args.uploaded), 'photos', 150) if args.uploaded else (reviews(), 'pilot', 50)
    if len(tasks) != count or any(len(t['annotations']) != 2 for t in tasks):
        raise ValueError('Проверьте число заданий и разметок')
    out = ROOT / f'scibox/{name}.json'
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + '\n')
    print(out, len(tasks))
