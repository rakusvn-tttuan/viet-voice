"""Lịch sử chuyển đổi (TTS/STT, kèm file đầu vào/đầu ra) và nhật ký thao tác.

Lưu trong VV_DATA (mặc định <repo>/data):
  viet-voice.db                  SQLite: bảng `history` (mỗi lượt chuyển đổi) và `audit` (mỗi thao tác qua API)
  files/YYYY-MM-DD/<id>/         input.wav | input.txt, output.wav | output.txt

VV_HISTORY=0 tắt ghi lịch sử (nhật ký thao tác vẫn ghi). VV_HISTORY_DAYS (mặc định 30, 0 = giữ mãi): xoá bản ghi và
file cũ hơn số ngày này (cả nhật ký thao tác, giữ gấp 3 lần).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from .config import ROOT

DATA_DIR = Path(os.environ.get("VV_DATA", ROOT / "data"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS history (
  id TEXT PRIMARY KEY, ts REAL NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, mode TEXT,
  model TEXT, engine TEXT, voice TEXT, input_text TEXT, output_text TEXT, input_file TEXT, output_file TEXT,
  audio_s REAL, ms INTEGER, error TEXT, client TEXT, params TEXT, meta TEXT, finished REAL);
CREATE INDEX IF NOT EXISTS history_ts ON history(ts);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, client TEXT, ua TEXT, method TEXT, path TEXT,
  action TEXT, status INTEGER, ms INTEGER, ref TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS audit_ts ON audit(ts);
"""
_COLS = ("id", "ts", "kind", "status", "mode", "model", "engine", "voice", "input_text", "output_text", "input_file",
         "output_file", "audio_s", "ms", "error", "client", "params", "meta", "finished")
_JSON_COLS = ("params", "meta")
FINAL = ("done", "error", "cancelled")


def enabled() -> bool:
    return os.environ.get("VV_HISTORY", "1").lower() not in ("0", "false", "no", "off")


def keep_days() -> float:
    try:
        return float(os.environ.get("VV_HISTORY_DAYS", "30"))
    except ValueError:
        return 30.0


class Store:
    def __init__(self, root: Path) -> None:
        self.root, self.files = root, root / "files"
        self.files.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(root / "viet-voice.db"), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(_SCHEMA)
            # gateway khởi động lại giữa chừng: lượt đang chạy không bao giờ xong
            self.db.execute("UPDATE history SET status='error', error='gateway khởi động lại khi đang xử lý' "
                            "WHERE status IN ('queued','running')")

    def close(self) -> None:
        with self.lock:
            self.db.close()

    # ---- history ----
    def create(self, kind: str, **f) -> str:
        hid = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        row = {"id": hid, "ts": time.time(), "kind": kind, "status": f.pop("status", "running"), **f}
        self._write("INSERT INTO history", row)
        return hid

    def update(self, hid: str, **f) -> None:
        f = {k: v for k, v in f.items() if k in _COLS and k != "id"}
        if not f:
            return
        if f.get("status") in FINAL:
            f.setdefault("finished", time.time())
        vals = [json.dumps(v, ensure_ascii=False) if k in _JSON_COLS and v is not None else v for k, v in f.items()]
        with self.lock:
            self.db.execute(f"UPDATE history SET {', '.join(k + '=?' for k in f)} WHERE id=?", (*vals, hid))

    def _write(self, head: str, row: dict) -> None:
        row = {k: (json.dumps(v, ensure_ascii=False) if k in _JSON_COLS and v is not None else v)
               for k, v in row.items() if k in _COLS}
        with self.lock:
            self.db.execute(f"{head} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

    def dir_of(self, hid: str) -> Path:
        return self.files / f"{hid[:4]}-{hid[4:6]}-{hid[6:8]}" / hid

    def put_file(self, hid: str, name: str, data: bytes | str) -> str:
        d = self.dir_of(hid)
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        if isinstance(data, str):
            p.write_text(data, encoding="utf-8")
        else:
            p.write_bytes(data)
        return p.relative_to(self.root).as_posix()

    def path(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        p = (self.root / rel).resolve()
        return p if p.is_relative_to(self.files.resolve()) and p.is_file() else None

    def get(self, hid: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM history WHERE id=?", (hid,)).fetchone()
        return _row(r) if r else None

    def list(self, kind: str | None = None, status: str | None = None, q: str | None = None,
             before: float | None = None, limit: int = 50) -> list[dict]:
        where, args = [], []
        if kind:
            where.append("kind=?"), args.append(kind)
        if status:
            where.append("status=?"), args.append(status)
        if q:
            where.append("(input_text LIKE ? OR output_text LIKE ? OR engine LIKE ? OR voice LIKE ?)")
            args += [f"%{q}%"] * 4
        if before:
            where.append("ts<?"), args.append(before)
        sql = "SELECT * FROM history" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC LIMIT ?"
        with self.lock:
            rows = self.db.execute(sql, (*args, max(1, min(limit, 500)))).fetchall()
        return [_row(r) for r in rows]

    def delete(self, hid: str) -> bool:
        with self.lock:
            n = self.db.execute("DELETE FROM history WHERE id=?", (hid,)).rowcount
        shutil.rmtree(self.dir_of(hid), ignore_errors=True)
        return n > 0

    # ---- audit ----
    def audit(self, **f) -> None:
        f.setdefault("ts", time.time())
        if isinstance(f.get("detail"), (dict, list)):
            f["detail"] = json.dumps(f["detail"], ensure_ascii=False)
        cols = [k for k in f if k in ("ts", "client", "ua", "method", "path", "action", "status", "ms", "ref", "detail")]
        with self.lock:
            self.db.execute(f"INSERT INTO audit ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                            tuple(f[k] for k in cols))

    def list_audit(self, action: str | None = None, before: float | None = None, limit: int = 100) -> list[dict]:
        where, args = [], []
        if action:
            where.append("action=?"), args.append(action)
        if before:
            where.append("ts<?"), args.append(before)
        sql = "SELECT * FROM audit" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC, id DESC LIMIT ?"
        with self.lock:
            rows = self.db.execute(sql, (*args, max(1, min(limit, 1000)))).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["time"] = datetime.fromtimestamp(d["ts"]).astimezone().isoformat(timespec="seconds")
            out.append(d)
        return out

    # ---- dọn ----
    def purge(self, days: float) -> int:
        if days <= 0:
            return 0
        cut = time.time() - days * 86400
        with self.lock:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM history WHERE ts<? AND status NOT IN ('queued','running')", (cut,))]
            self.db.execute("DELETE FROM audit WHERE ts<?", (time.time() - 3 * days * 86400,))
        for hid in ids:
            self.delete(hid)
        for d in self.files.iterdir() if self.files.exists() else []:   # thư mục ngày đã rỗng
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        return len(ids)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in _JSON_COLS:
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except ValueError:
                pass
    d["time"] = datetime.fromtimestamp(d["ts"]).astimezone().isoformat(timespec="seconds")
    base = f"/v1/history/{d['id']}"
    d["url"] = base
    d["input_url"] = base + "/input" if d.get("input_file") else None
    d["output_url"] = base + "/output" if d.get("output_file") else None
    return d


_store: Store | None = None
_store_lock = threading.Lock()


def store() -> Store:
    global _store
    with _store_lock:
        if _store is None or _store.root != DATA_DIR:
            if _store is not None:
                _store.close()
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            _store = Store(DATA_DIR)
        return _store


def reset() -> None:
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = None


def client_of(headers, peer: tuple | None) -> str:
    """IP thật của client: Cloudflare (cf-connecting-ip) → x-forwarded-for → địa chỉ kết nối."""
    ip = headers.get("cf-connecting-ip") or (headers.get("x-forwarded-for") or "").split(",")[0].strip()
    return ip or (peer[0] if peer else "")
