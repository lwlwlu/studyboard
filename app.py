"""
StudyBoard AI - планировщик дня с нейросетью.
Запуск:  python app.py     Адрес: http://127.0.0.1:5000
"""
import json
import os
import re
import sqlite3

import numpy as np
from flask import Flask, jsonify, render_template, request

from neural import MLP
from planner import CATEGORIES, N_FEAT, STEP, build_plan, features, fmt, prior_data

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "studyboard.db")
app = Flask(__name__)

DAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
SHORT = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
DEFAULT_SETTINGS = {"wake": 450, "sleep": 480, "routine": 40}   # 07:30, 8 часов, 40 минут


# ---------------------------------------------------------------- база данных

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def pretrained_model():
    """Нейросеть с начальными «знаниями» о том, когда удобно делать дела."""
    model = MLP(N_FEAT)
    X, y = prior_data()
    model.train(X, y, epochs=1500, lr=1.0)
    return model


def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, start INTEGER, end INTEGER, category TEXT);
    CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, duration INTEGER, category TEXT);
    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value INTEGER);
    CREATE TABLE IF NOT EXISTS samples (id INTEGER PRIMARY KEY AUTOINCREMENT, x TEXT, y REAL);
    CREATE TABLE IF NOT EXISTS model (id INTEGER PRIMARY KEY, weights TEXT, loss REAL);
    CREATE TABLE IF NOT EXISTS days (day INTEGER PRIMARY KEY, saved INTEGER NOT NULL DEFAULT 0);
    """)
    for table in ("events", "tasks"):                # день недели: 0 = понедельник ... 6 = воскресенье
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
        if "day" not in cols:
            con.execute(f"ALTER TABLE {table} ADD COLUMN day INTEGER NOT NULL DEFAULT 0")
    cols = [r[1] for r in con.execute("PRAGMA table_info(tasks)")]
    for col in ("min_start", "max_start"):          # договорённости «не раньше / не позже»
        if col not in cols:
            con.execute(f"ALTER TABLE tasks ADD COLUMN {col} INTEGER")
    for k, v in DEFAULT_SETTINGS.items():
        con.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))
    if con.execute("SELECT COUNT(*) FROM model").fetchone()[0] == 0:
        con.execute("INSERT INTO model (id, weights, loss) VALUES (1, ?, 0)",
                    (json.dumps(pretrained_model().to_dict()),))
    con.commit()
    con.close()


def load_model(con):
    row = con.execute("SELECT weights FROM model WHERE id = 1").fetchone()
    return MLP.from_dict(json.loads(row["weights"]))


def save_model(con, model, loss):
    con.execute("UPDATE model SET weights = ?, loss = ? WHERE id = 1",
                (json.dumps(model.to_dict()), loss))


def get_settings(con):
    return {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM settings")}


def parse_time(text):
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(text))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def req_day(body=None):
    """Номер дня недели (0-6) из адреса ?day=... или из JSON."""
    v = request.args.get("day")
    if v is None and isinstance(body, dict):
        v = body.get("day")
    try:
        v = int(v)
    except (TypeError, ValueError):
        return 0
    return v if 0 <= v <= 6 else 0


def mark_unsaved(con, day):
    con.execute("INSERT OR REPLACE INTO days (day, saved) VALUES (?, 0)", (day,))


def err(msg, code=400):
    return jsonify({"error": msg}), code


# ---------------------------------------------------------------- обучение

def retrain(con, model):
    """Дообучаем нейросеть: начальные знания + все оценки пользователя (они важнее)."""
    Xp, yp = prior_data(n=300, seed=7)
    rows = con.execute("SELECT x, y FROM samples").fetchall()
    if not rows:
        return 0.0
    Xf = np.array([json.loads(r["x"]) for r in rows])
    yf = np.array([r["y"] for r in rows])
    X = np.vstack([Xp, Xf])
    y = np.concatenate([yp, yf])
    w = np.concatenate([np.ones(len(Xp)), np.full(len(Xf), 3.0)])
    return model.train(X, y, weights=w, epochs=400, lr=1.0)


def add_sample(con, cat, start, dur, bed, label):
    con.execute("INSERT INTO samples (x, y) VALUES (?, ?)",
                (json.dumps(features(cat, start, dur, bed)), label))


# ---------------------------------------------------------------- состояние

def full_state(con, day=0):
    settings = get_settings(con)
    all_events = [dict(r) for r in con.execute("SELECT * FROM events ORDER BY start")]
    all_tasks = [dict(r) for r in con.execute("SELECT * FROM tasks ORDER BY id")]
    saved = {r["day"]: bool(r["saved"]) for r in con.execute("SELECT day, saved FROM days")}
    model = load_model(con)

    week, cur = [], None
    for d in range(7):
        ev = [e for e in all_events if e["day"] == d]
        tk = [t for t in all_tasks if t["day"] == d]
        blocks, unplaced, bed = build_plan(model, settings, ev, tk)
        week.append({
            "day": d, "name": DAYS[d], "short": SHORT[d], "saved": saved.get(d, False),
            "events": len(ev), "tasks": len(tk), "unplaced": unplaced,
            "items": [{"start_text": b["start_text"], "end_text": b["end_text"], "name": b["name"],
                       "type": b["type"], "category": b["category"]}
                      for b in blocks if b["type"] in ("fixed", "task")],
        })
        if d == day:
            cur = (ev, tk, blocks, unplaced, bed)

    ev, tk, blocks, unplaced, bed = cur
    heat = {c: [round(float(model.predict([features(c, h * 60, 60, bed)])[0]), 2) for h in range(24)]
            for c in CATEGORIES}
    n = con.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    loss = con.execute("SELECT loss FROM model WHERE id = 1").fetchone()["loss"]
    for e in ev:
        e["start_text"], e["end_text"] = fmt(e["start"]), fmt(e["end"])
    return {
        "day": day, "day_name": DAYS[day],
        "settings": {"wake": fmt(settings["wake"]), "sleep_h": settings["sleep"] / 60,
                     "routine": settings["routine"], "bed": fmt(bed)},
        "events": ev, "tasks": tk, "plan": blocks, "unplaced": unplaced, "week": week,
        "brain": {"samples": n, "loss": round(loss, 3), "heat": heat, "categories": CATEGORIES},
    }


# ---------------------------------------------------------------- маршруты

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    con = db()
    data = full_state(con, req_day())
    con.close()
    return jsonify(data)


@app.route("/api/settings", methods=["PUT"])
def api_settings():
    d = request.get_json(silent=True) or {}
    wake = parse_time(d.get("wake"))
    try:
        sleep_h = float(d.get("sleep_h"))
        routine = int(d.get("routine"))
    except (TypeError, ValueError):
        return err("Проверьте числа в настройках.")
    if wake is None:
        return err("Время подъёма в формате ЧЧ:ММ, например 07:30.")
    if not 4 <= sleep_h <= 12:
        return err("Сон: от 4 до 12 часов.")
    if not 0 <= routine <= 180:
        return err("Сборы: от 0 до 180 минут.")
    con = db()
    for k, v in (("wake", wake), ("sleep", int(sleep_h * 60)), ("routine", routine)):
        con.execute("UPDATE settings SET value = ? WHERE key = ?", (v, k))
    con.commit()
    data = full_state(con, req_day(d))
    con.close()
    return jsonify(data)


@app.route("/api/events", methods=["POST"])
def api_event_add():
    d = request.get_json(silent=True) or {}
    day = req_day(d)
    name = str(d.get("name", "")).strip()
    s, e = parse_time(d.get("start")), parse_time(d.get("end"))
    cat = d.get("category")
    if not name or len(name) > 60:
        return err("Введите название события (до 60 символов).")
    if s is None or e is None:
        return err("Время в формате ЧЧ:ММ, например 12:10.")
    if e <= s:
        return err("Конец события должен быть позже начала.")
    if cat not in CATEGORIES:
        return err("Выберите категорию.")
    con = db()
    con.execute("INSERT INTO events (name, start, end, category, day) VALUES (?, ?, ?, ?, ?)",
                (name, s, e, cat, day))
    mark_unsaved(con, day)
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/events/<int:eid>", methods=["DELETE"])
def api_event_del(eid):
    day = req_day()
    con = db()
    con.execute("DELETE FROM events WHERE id = ?", (eid,))
    mark_unsaved(con, day)
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/tasks", methods=["POST"])
def api_task_add():
    d = request.get_json(silent=True) or {}
    day = req_day(d)
    name = str(d.get("name", "")).strip()
    cat = d.get("category")
    try:
        dur = int(d.get("duration"))
    except (TypeError, ValueError):
        return err("Длительность - число минут.")
    if not name or len(name) > 60:
        return err("Введите название дела (до 60 символов).")
    if not 15 <= dur <= 600:
        return err("Длительность: от 15 до 600 минут.")
    if cat not in CATEGORIES:
        return err("Выберите категорию.")
    con = db()
    con.execute("INSERT INTO tasks (name, duration, category, day) VALUES (?, ?, ?, ?)", (name, dur, cat, day))
    mark_unsaved(con, day)
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/tasks/<int:tid>", methods=["DELETE"])
def api_task_del(tid):
    day = req_day()
    con = db()
    con.execute("DELETE FROM tasks WHERE id = ?", (tid,))
    mark_unsaved(con, day)
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/copy", methods=["POST"])
def api_copy():
    """Копирует жёсткие события (пары, дорогу) из другого дня недели."""
    d = request.get_json(silent=True) or {}
    day = req_day(d)
    try:
        source = int(d.get("source"))
    except (TypeError, ValueError):
        return err("Не указан день, откуда копировать.")
    if not 0 <= source <= 6 or source == day:
        return err("Выберите другой день для копирования.")
    con = db()
    have = {(r["name"], r["start"], r["end"]) for r in
            con.execute("SELECT name, start, end FROM events WHERE day = ?", (day,))}
    copied = 0
    for r in con.execute("SELECT * FROM events WHERE day = ?", (source,)).fetchall():
        if (r["name"], r["start"], r["end"]) not in have:
            con.execute("INSERT INTO events (name, start, end, category, day) VALUES (?, ?, ?, ?, ?)",
                        (r["name"], r["start"], r["end"], r["category"], day))
            copied += 1
    if copied:
        mark_unsaved(con, day)
    con.commit()
    data = full_state(con, day)
    data["copied"] = copied
    con.close()
    return jsonify(data)


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Оценка блока расписания: like / dislike / earlier / later."""
    d = request.get_json(silent=True) or {}
    day = req_day(d)
    action = d.get("action")
    cat = d.get("category")
    try:
        start, dur = int(d.get("start")), int(d.get("duration"))
    except (TypeError, ValueError):
        return err("Неверные данные блока.")
    if action not in ("like", "dislike", "earlier", "later") or cat not in CATEGORIES:
        return err("Неверное действие.")
    con = db()
    settings = get_settings(con)
    bed = settings["wake"] + 1440 - settings["sleep"]
    first = settings["wake"] + settings["routine"]
    if action == "like":
        add_sample(con, cat, start, dur, bed, 1.0)
    else:
        add_sample(con, cat, start, dur, bed, 0.0)
        if action in ("earlier", "later"):
            shift = -60 if action == "earlier" else 60
            new = start + shift
            if new >= first and new + dur <= bed:
                add_sample(con, cat, new, dur, bed, 1.0)
    tid = d.get("task_id")
    if isinstance(tid, int) and action == "later":
        con.execute("UPDATE tasks SET min_start = ?, max_start = NULL WHERE id = ?", (start + STEP, tid))
    elif isinstance(tid, int) and action == "earlier":
        con.execute("UPDATE tasks SET max_start = ?, min_start = NULL WHERE id = ?", (start - STEP, tid))
    mark_unsaved(con, day)
    model = load_model(con)
    loss = retrain(con, model)
    save_model(con, model, loss)
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/save-day", methods=["POST"])
def api_save_day():
    """«Запомнить день»: день отмечается готовым, нейросеть учится на нём."""
    d = request.get_json(silent=True) or {}
    day = req_day(d)
    con = db()
    data = full_state(con, day)
    settings = get_settings(con)
    bed = settings["wake"] + 1440 - settings["sleep"]
    added = 0
    for b in data["plan"]:
        if b["type"] == "task":
            add_sample(con, b["category"], b["start"], b["duration"], bed, 1.0)
            added += 1
    if added:
        model = load_model(con)
        loss = retrain(con, model)
        save_model(con, model, loss)
    con.execute("INSERT OR REPLACE INTO days (day, saved) VALUES (?, 1)", (day,))
    con.commit()
    data = full_state(con, day)
    con.close()
    return jsonify(data)


@app.route("/api/reset-brain", methods=["POST"])
def api_reset_brain():
    d = request.get_json(silent=True) or {}
    con = db()
    con.execute("DELETE FROM samples")
    con.execute("UPDATE tasks SET min_start = NULL, max_start = NULL")
    con.execute("UPDATE model SET weights = ?, loss = 0 WHERE id = 1",
                (json.dumps(pretrained_model().to_dict()),))
    con.commit()
    data = full_state(con, req_day(d))
    con.close()
    return jsonify(data)


init_db()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
