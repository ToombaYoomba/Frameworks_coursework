#!/usr/bin/env python3
"""
Метрики согласия двух аннотаторов (требование ТЗ: «доказательство качества разметки»).

Два режима:

  Текст — два CSV с одинаковыми id и колонкой метки:
    python vision/agreement.py text \
        --a text/manual_work/reviews_pilot_1.csv \
        --b text/manual_work/reviews_pilot_2.csv \
        --id review_id --label predicted_rating --ordinal

  Картинки — две выгрузки Label Studio; рамки сопоставляются по IoU:
    python vision/agreement.py boxes \
        --a image/export_a.json --b image/export_b.json --iou 0.5

Считаются: процент согласия, каппа Коэна, альфа Криппендорфа
(номинальная, для порядковых шкал ещё и порядковая), матрица ошибок.
Для рамок дополнительно: сколько объектов нашли оба, сколько только один,
средний IoU и разбивка согласия по фотографиям.
"""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ метрики
def percent_agreement(x, y):
    return sum(1 for a, b in zip(x, y) if a == b) / len(x)


def cohen_kappa(x, y):
    n = len(x)
    cats = sorted(set(x) | set(y))
    cx, cy = Counter(x), Counter(y)
    po = percent_agreement(x, y)
    pe = sum(cx[c] / n * cy[c] / n for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def krippendorff_alpha(x, y, level="nominal"):
    """Альфа Криппендорфа для двух кодировщиков и полных данных."""
    cats = sorted(set(x) | set(y), key=lambda v: (float(v) if level == "ordinal" else 0, v))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)

    # матрица совпадений: каждая единица даёт две упорядоченные пары
    o = [[0.0] * k for _ in range(k)]
    for a, b in zip(x, y):
        o[idx[a]][idx[b]] += 1.0
        o[idx[b]][idx[a]] += 1.0
    nc = [sum(row) for row in o]
    n = sum(nc)

    if level == "ordinal":
        # метрика расхождения по рангам
        def delta2(c, kk):
            lo, hi = (c, kk) if c <= kk else (kk, c)
            s = sum(nc[g] for g in range(lo, hi + 1))
            return (s - (nc[c] + nc[kk]) / 2.0) ** 2
    else:
        def delta2(c, kk):
            return 0.0 if c == kk else 1.0

    do = sum(o[c][kk] * delta2(c, kk) for c in range(k) for kk in range(k))
    de = sum(nc[c] * nc[kk] * delta2(c, kk) for c in range(k) for kk in range(k)) / (n - 1)
    return 1.0 - do / de if de else float("nan")


def interpret(kappa):
    for lim, txt in ((0.0, "нет согласия"), (0.20, "незначительное"), (0.40, "слабое"),
                     (0.60, "умеренное"), (0.80, "существенное"), (1.01, "почти полное")):
        if kappa < lim:
            return txt
    return "почти полное"


def report(x, y, title, ordinal=False):
    print(f"\n=== {title} ===")
    print(f"  единиц разметки: {len(x)}")
    po = percent_agreement(x, y)
    k = cohen_kappa(x, y)
    print(f"  процент согласия:        {po*100:.1f}%")
    print(f"  каппа Коэна:             {k:.3f}  ({interpret(k)})")
    print(f"  альфа Криппендорфа:      {krippendorff_alpha(x, y):.3f}  (номинальная)")
    if ordinal:
        try:
            print(f"  альфа Криппендорфа:      {krippendorff_alpha(x, y, 'ordinal'):.3f}  (порядковая)")
        except (ValueError, ZeroDivisionError):
            pass
    cats = sorted(set(x) | set(y))
    if 1 < len(cats) <= 8:
        print("\n  матрица ошибок (строки — аннотатор 1, столбцы — аннотатор 2):")
        w = max(max(len(str(c)) for c in cats), 5)
        print("    " + " " * w + " | " + " ".join(f"{str(c):>{w}}" for c in cats))
        for a in cats:
            row = [sum(1 for p, q in zip(x, y) if p == a and q == b) for b in cats]
            print(f"    {str(a):>{w}} | " + " ".join(f"{v:>{w}}" for v in row))
        dis = Counter((p, q) for p, q in zip(x, y) if p != q)
        if dis:
            print("\n  частые расхождения:")
            for (p, q), c in dis.most_common(5):
                print(f"    «{p}» против «{q}»: {c}")


# ------------------------------------------------------------ текст
def run_text(a):
    def load(path, idc):
        with io.open(path, encoding="utf-8-sig", newline="") as f:
            return {r[idc]: r for r in csv.DictReader(f)}
    A, B = load(a.a, a.id), load(a.b, a.id)
    ids = sorted(set(A) & set(B), key=lambda v: (len(v), v))
    only = (set(A) ^ set(B))
    print(f"Файлы: {Path(a.a).name} и {Path(a.b).name}")
    print(f"Общих единиц: {len(ids)}" + (f", только у одного: {len(only)}" if only else ""))
    for col in a.label:
        x = [A[i][col] for i in ids]
        y = [B[i][col] for i in ids]
        report(x, y, col, ordinal=a.ordinal and all(v.strip().isdigit() for v in x + y))


# ------------------------------------------------------------ рамки
def iou(p, q):
    ix0, iy0 = max(p[0], q[0]), max(p[1], q[1])
    ix1, iy1 = min(p[2], q[2]), min(p[3], q[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_ls(path):
    out = {}
    for t in json.loads(Path(path).read_text(encoding="utf-8")):
        f = (t.get("data") or {}).get("file")
        if not f:
            f = (t.get("data") or {}).get("image", "").split("?d=")[-1].split("selected/")[-1]
        anns = [x for x in (t.get("annotations") or []) if not x.get("was_cancelled")]
        if not anns:
            continue
        ann = max(anns, key=lambda x: (x.get("updated_at") or ""))
        boxes = []
        for r in ann.get("result") or []:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            boxes.append(((v["x"], v["y"], v["x"] + v["width"], v["y"] + v["height"]),
                          v["rectanglelabels"][0]))
        out[f] = boxes
    return out


def run_boxes(a):
    A, B = load_ls(a.a), load_ls(a.b)
    files = sorted(set(A) & set(B))
    print(f"Выгрузки: {Path(a.a).name} и {Path(a.b).name}")
    print(f"Общих фотографий: {len(files)}")
    print(f"Объектов: аннотатор 1 — {sum(len(A[f]) for f in files)}, "
          f"аннотатор 2 — {sum(len(B[f]) for f in files)}")

    xs, ys, ious = [], [], []
    only_a = only_b = 0
    per_photo = {}
    for f in files:
        ba, bb = A[f], B[f]
        used, pairs = set(), []
        for i, (box, cls) in enumerate(ba):
            best, bj = 0.0, -1
            for j, (box2, _) in enumerate(bb):
                if j in used:
                    continue
                v = iou(box, box2)
                if v > best:
                    best, bj = v, j
            if bj >= 0 and best >= a.iou:
                used.add(bj)
                pairs.append((cls, bb[bj][1], best))
        for ca, cb, v in pairs:
            xs.append(ca); ys.append(cb); ious.append(v)
        ua, ub = len(ba) - len(pairs), len(bb) - len(pairs)
        only_a += ua; only_b += ub
        tot = len(ba) + len(bb)
        matched_same = sum(1 for ca, cb, _ in pairs if ca == cb)
        per_photo[f] = (2 * matched_same / tot) if tot else 1.0

    tot_boxes = sum(len(A[f]) for f in files) + sum(len(B[f]) for f in files)
    print(f"\n--- обнаружение объектов (IoU >= {a.iou}) ---")
    print(f"  нашли оба:               {len(xs)}")
    print(f"  только аннотатор 1:      {only_a}")
    print(f"  только аннотатор 2:      {only_b}")
    print(f"  согласие по наличию:     {2*len(xs)/tot_boxes*100:.1f}%  (F1-подобная мера)")
    if ious:
        s = sorted(ious)
        print(f"  средний IoU совпавших:   {sum(s)/len(s):.3f}, медиана {s[len(s)//2]:.3f}")

    if xs:
        report(xs, ys, "класс совпавших объектов")

    bad = sorted((v, f) for f, v in per_photo.items() if v < 0.999)
    print(f"\n--- согласие по фотографиям ---")
    print(f"  полное совпадение: {sum(1 for v in per_photo.values() if v > 0.999)} из {len(files)}")
    if bad:
        print("  худшие:")
        for v, f in bad[:12]:
            print(f"    {f}: {v*100:.0f}%")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("text")
    t.add_argument("--a", required=True); t.add_argument("--b", required=True)
    t.add_argument("--id", default="review_id")
    t.add_argument("--label", nargs="+", required=True)
    t.add_argument("--ordinal", action="store_true")
    b = sub.add_parser("boxes")
    b.add_argument("--a", required=True); b.add_argument("--b", required=True)
    b.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    (run_text if a.mode == "text" else run_boxes)(a)


if __name__ == "__main__":
    main()
