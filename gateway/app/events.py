"""Bus sự kiện trong tiến trình: services/admin đẩy sự kiện, /events (SSE) phát lại cho trình duyệt."""
from __future__ import annotations

import asyncio
import json
from collections import deque


class Bus:
    def __init__(self) -> None:
        self.last: dict[str, object] = {}             # payload gần nhất mỗi loại (phát lại cho client mới)
        self.jobs: deque[dict] = deque(maxlen=100)
        self._subs: set[asyncio.Queue] = set()
        self._seq = 0

    # ---- đăng ký ----
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    @property
    def clients(self) -> int:
        return len(self._subs)

    # ---- phát ----
    def emit(self, type_: str, data, keep: bool = True) -> None:
        if keep:
            self.last[type_] = data
        msg = f"event: {type_}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for q in list(self._subs):
            if q.full():                     # client chậm: bỏ tin cũ nhất
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)

    def next_job_id(self) -> int:
        self._seq += 1
        return self._seq

    def job_event(self, j: dict) -> None:
        for i, x in enumerate(self.jobs):
            if x["id"] == j["id"]:
                self.jobs[i] = j
                break
        else:
            self.jobs.append(j)
        self.emit("job", j, keep=False)

    def snapshot_messages(self) -> list[str]:
        """Tin gửi ngay cho client mới kết nối."""
        out = [f"event: {t}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n" for t, d in self.last.items()]
        out.append(f"event: jobs\ndata: {json.dumps(list(self.jobs), ensure_ascii=False)}\n\n")
        return out


bus = Bus()
