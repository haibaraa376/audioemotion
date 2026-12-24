"""识别记录、质检任务和窗口明细。"""

from contextlib import closing, contextmanager
import csv
from datetime import datetime, timezone
import io
import json
import sqlite3

from src.settings import PROJECT_ROOT

ROOT = PROJECT_ROOT / "outputs"
DB = ROOT / "app.db"
MEDIA = ROOT / "app_media"


@contextmanager
def connection():
    with closing(sqlite3.connect(DB)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        yield db


def initialize():
    MEDIA.mkdir(parents=True, exist_ok=True)
    with connection() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS recognition_records (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
            filename TEXT NOT NULL, audio_key TEXT NOT NULL, noisy_audio_key TEXT,
            model_ids TEXT NOT NULL, duration_s REAL NOT NULL, result_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS qc_tasks (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
            model_id TEXT NOT NULL, threshold REAL NOT NULL, negative_labels TEXT NOT NULL,
            status TEXT NOT NULL, total INTEGER NOT NULL, success_count INTEGER NOT NULL,
            failed_count INTEGER NOT NULL, result_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS qc_segments (
            id INTEGER PRIMARY KEY, task_id TEXT NOT NULL REFERENCES qc_tasks(id) ON DELETE CASCADE,
            file_index INTEGER NOT NULL, segment_index INTEGER NOT NULL,
            start_s REAL NOT NULL, end_s REAL NOT NULL, status TEXT NOT NULL,
            emotion TEXT, confidence REAL, probabilities TEXT, flagged INTEGER NOT NULL,
            UNIQUE(task_id, file_index, segment_index)
        );
        CREATE INDEX IF NOT EXISTS recognition_time ON recognition_records(created_at);
        CREATE INDEX IF NOT EXISTS qc_time ON qc_tasks(created_at);
        """)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def save(kind, uid, result):
    now = datetime.now(timezone.utc).isoformat()
    with connection() as db:
        if kind in ("predict", "noise"):
            ids = [result["model_id"]] if kind == "predict" else list(result["models"])
            stored = {k: v for k, v in result.items() if k not in ("audio_preview", "previews")}
            db.execute("INSERT INTO recognition_records VALUES (?,?,?,?,?,?,?,?,?)", (
                uid, kind, now, result["filename"], result["audio_key"], result.get("noisy_audio_key"),
                encode(ids), result["duration_s"], encode(stored)))
            return
        items = result["items"] if kind == "batch" else [result]
        stored = {k: v for k, v in result.items() if k not in ("items", "segments")}
        if kind == "batch":
            stored["items"] = [{k: v for k, v in item.items() if k != "segments"} for item in items]
        count = sum(item["status"] == "ok" for item in items)
        status = "completed" if count == len(items) else "partial" if count else "failed"
        db.execute("INSERT INTO qc_tasks VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            uid, kind, now, result["model_id"], result["threshold"], encode(result["negative_labels"]),
            status, len(items), count, len(items) - count, encode(stored)))
        for i, item in enumerate(items):
            db.executemany("INSERT INTO qc_segments VALUES (NULL,?,?,?,?,?,?,?,?,?,?)", (
                (uid, i, j, seg["start_s"], seg["end_s"], seg["status"], seg["emotion"],
                 seg["confidence"], encode(seg["probabilities"]) if seg["probabilities"] else None,
                 int(seg["flagged"])) for j, seg in enumerate(item.get("segments", []))
            ))


def history(kind=None, model_id=None, q="", uid=None, limit=None, offset=0):
    query = """
        SELECT id,kind,created_at,model_ids,result_json FROM recognition_records
        UNION ALL
        SELECT id,kind,created_at,json_array(model_id),result_json FROM qc_tasks
    """
    where = """ WHERE (? IS NULL OR kind=?) AND (? IS NULL OR id=?)
        AND (? IS NULL OR EXISTS (SELECT 1 FROM json_each(model_ids) WHERE value=?))
        AND (?='' OR instr(lower(json_extract(result_json,'$.filename')),lower(?))
             OR EXISTS (SELECT 1 FROM json_each(result_json,'$.items')
                        WHERE instr(lower(json_extract(value,'$.filename')),lower(?))))
    """
    args = (kind, kind, uid, uid, model_id, model_id, q, q, q)
    query = f"FROM ({query})" + where
    with connection() as db:
        total = db.execute("SELECT count(*) " + query, args).fetchone()[0]
        rows = db.execute("SELECT * " + query + " ORDER BY created_at DESC LIMIT ? OFFSET ?",
                          (*args, limit or -1, offset))
        items = []
        for row in rows:
            result = json.loads(row["result_json"])
            item = dict(id=row["id"], kind=row["kind"], created_at=row["created_at"],
                        model_ids=json.loads(row["model_ids"]))
            if limit is None:
                item.update(result)
            else:
                item["filename"] = result["filename"] if "filename" in result else "、".join(
                    f["filename"] for f in result["items"])
                for key in ("emotion", "confidence", "actual_snr_db", "flagged_ratio", "duration_s",
                            "success_count", "failed_count", "total", "valid_window_count"):
                    if key in result:
                        item[key] = result[key]
            items.append(item)
        return dict(items=items, total=total)


def detail(uid, kind=None):
    with connection() as db:
        db.execute("BEGIN")
        for table in ("recognition_records", "qc_tasks"):
            row = db.execute(f"SELECT * FROM {table} WHERE id=?", (uid,)).fetchone()
            if row:
                break
        if not row or (kind and row["kind"] != kind):
            return None
        result = json.loads(row["result_json"])
        result.update(id=uid, kind=row["kind"], created_at=row["created_at"])
        if table == "qc_tasks":
            result["task_status"] = row["status"]
            items = result.get("items", [result])
            for item in items:
                if item["status"] == "ok":
                    item["segments"] = []
            for seg in db.execute("""SELECT * FROM qc_segments WHERE task_id=?
                                     ORDER BY file_index, segment_index""", (uid,)):
                data = {k: seg[k] for k in ("start_s", "end_s", "status", "emotion", "confidence")}
                data.update(probabilities=json.loads(seg["probabilities"]) if seg["probabilities"] else None,
                            flagged=bool(seg["flagged"]))
                items[seg["file_index"]]["segments"].append(data)
        return result


def media_keys(uid):
    with connection() as db:
        row = db.execute("SELECT audio_key,noisy_audio_key FROM recognition_records WHERE id=?", (uid,)).fetchone()
        if row:
            return {key for key in row if key}
        row = db.execute("SELECT result_json FROM qc_tasks WHERE id=?", (uid,)).fetchone()
        if not row:
            return set()
        result = json.loads(row[0])
        return {item["audio_key"] for item in result.get("items", [result]) if item["status"] == "ok"}


def exists(uid):
    with connection() as db:
        return db.execute("SELECT 1 FROM recognition_records WHERE id=? UNION ALL "
                          "SELECT 1 FROM qc_tasks WHERE id=?", (uid, uid)).fetchone() is not None


def delete(uid, kind):
    table = "recognition_records" if kind in ("predict", "noise") else "qc_tasks"
    with connection() as db:
        return db.execute(f"DELETE FROM {table} WHERE id=? AND kind=?", (uid, kind)).rowcount


def export(items):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["ID", "类型", "时间", "文件名", "模型", "状态", "时长(s)", "情感", "分数",
                     "带噪情感", "带噪分数", "实测SNR(dB)", "疑似时长(s)", "疑似比例"])
    for item in items:
        prefix = [item["id"], item["kind"], item["created_at"]]
        for file in item.get("items", [item]):
            name = file["filename"]
            if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
                name = "'" + name
            for model in item["model_ids"]:
                pair = item.get("models", {}).get(model, {})
                clean = pair.get("clean", file)
                noisy = pair.get("noisy", {})
                writer.writerow([*prefix, name, model, file.get("status", "ok"), file.get("duration_s"),
                                 clean.get("emotion"), clean.get("confidence"), noisy.get("emotion"),
                                 noisy.get("confidence"), item.get("actual_snr_db"),
                                 file.get("flagged_duration_s"), file.get("flagged_ratio")])
    return stream.getvalue().encode("utf-8-sig")
