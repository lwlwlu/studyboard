"""Составление расписания: правила + оценки нейросети."""
import math
import numpy as np

CATEGORIES = ["учёба", "быт", "спорт", "личное", "отдых"]
N_FEAT = 10
STEP = 15                      # шаг сетки времени, минут
PRIORITY = {c: i for i, c in enumerate(CATEGORIES)}   # кого размещать первым


def fmt(m):
    m = int(m) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def features(cat, start, dur, bed):
    """Превращает «дело + время» в 10 чисел для нейросети."""
    onehot = [1.0 if cat == c else 0.0 for c in CATEGORIES]
    ang = 2 * math.pi * (start % 1440) / 1440
    to_bed = max(0.0, min(1.0, (bed - (start + dur)) / 600))
    return onehot + [math.sin(ang), math.cos(ang), (start % 1440) / 1440,
                     min(dur, 240) / 240, to_bed]


# ---------- «школьные знания» для начального обучения ----------

def _g(h, mu, sigma):
    return math.exp(-((h - mu) ** 2) / (2 * sigma ** 2))


def prior_pref(cat, start, dur):
    """Здравый смысл: когда обычно удобно делать какое дело (0..1)."""
    h = ((start + dur / 2) / 60) % 24
    if cat == "учёба":
        v = _g(h, 15, 4.5)
    elif cat == "отдых":
        v = _g(h, 20, 3.0)
    elif cat == "спорт":
        v = max(_g(h, 8.5, 1.5), _g(h, 18.5, 2.0))
    elif cat == "личное":
        v = _g(h, 19, 3.0)
    else:  # быт
        v = max(_g(h, 9, 2.0), _g(h, 19, 2.0))
    return 0.05 + 0.9 * v


def prior_data(n=700, seed=1):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        cat = CATEGORIES[rng.integers(len(CATEGORIES))]
        start = int(rng.integers(0, 96)) * STEP
        dur = int(rng.integers(1, 13)) * STEP
        X.append(features(cat, start, dur, 1410))
        y.append(prior_pref(cat, start, dur))
    return np.array(X), np.array(y)


# ---------- сборка расписания ----------

def _subtract(free, s, e):
    out = []
    for a, b in free:
        if e <= a or s >= b:
            out.append((a, b))
        else:
            if a < s:
                out.append((a, s))
            if e < b:
                out.append((e, b))
    return out


def _best_slot(model, free, cat, dur, bed, lo=0, hi=10 ** 6):
    cands = []
    for a, b in free:
        s = ((a + STEP - 1) // STEP) * STEP
        while s + dur <= b:
            if lo <= s <= hi:
                cands.append(s)
            s += STEP
    if not cands:
        return None
    X = np.array([features(cat, s, dur, bed) for s in cands])
    scores = model.predict(X) - 0.00002 * np.array(cands)   # лёгкий приоритет «раньше»
    return cands[int(np.argmax(scores))]


def build_plan(model, settings, events, tasks):
    wake = settings["wake"]
    routine = settings["routine"]
    bed = wake + 1440 - settings["sleep"]
    start_free = wake + routine
    free = [(start_free, bed)] if bed > start_free else []

    blocks = []
    blocks.append({"type": "sleep", "name": "Сон (до подъёма)", "start": 0, "end": wake, "category": ""})
    blocks.append({"type": "routine", "name": "Утренние сборы", "start": wake, "end": start_free, "category": ""})
    blocks.append({"type": "sleep", "name": "Сон", "start": bed, "end": 1440 if bed < 1440 else bed + 1, "category": ""})

    for ev in events:
        s, e = max(ev["start"], start_free), min(ev["end"], bed)
        if e > s:
            free = _subtract(free, s, e)
            blocks.append({"type": "fixed", "name": ev["name"], "start": ev["start"],
                           "end": ev["end"], "category": ev["category"]})

    unplaced = []
    order = sorted(tasks, key=lambda t: (PRIORITY.get(t["category"], 9), -t["duration"]))
    for t in order:
        lo = t.get("min_start") or 0
        hi = t.get("max_start") or 10 ** 6
        s = _best_slot(model, free, t["category"], t["duration"], bed, lo, hi)
        if s is None and (lo or hi < 10 ** 6):      # договорённость невыполнима - игнорируем её
            s = _best_slot(model, free, t["category"], t["duration"], bed)
        if s is not None:
            free = _subtract(free, s, s + t["duration"])
            blocks.append({"type": "task", "name": t["name"], "start": s, "task_id": t.get("id"),
                           "end": s + t["duration"], "category": t["category"]})
            continue
        # целиком не помещается - пробуем разбить на части по 60 минут
        left, part, placed_any = t["duration"], 1, False
        parts = []
        while left > 0:
            d = min(60, left)
            s = _best_slot(model, free, t["category"], d, bed)
            if s is None:
                break
            free = _subtract(free, s, s + d)
            parts.append((s, d))
            left -= d
        if left > 0 and not parts:
            unplaced.append(f'{t["name"]} ({t["duration"]} мин)')
            continue
        for i, (s, d) in enumerate(parts, 1):
            blocks.append({"type": "task", "name": f'{t["name"]} (часть {i}/{len(parts)})',
                           "start": s, "end": s + d, "category": t["category"], "task_id": t.get("id")})
        if left > 0:
            unplaced.append(f'{t["name"]}: не хватило {left} мин')

    for a, b in free:
        if b - a >= STEP:
            blocks.append({"type": "free", "name": "Свободное время", "start": a, "end": b, "category": ""})

    blocks.sort(key=lambda x: (x["start"], x["end"]))
    for b in blocks:
        b["start_text"], b["end_text"] = fmt(b["start"]), fmt(b["end"])
        b["duration"] = b["end"] - b["start"]
    return blocks, unplaced, bed
