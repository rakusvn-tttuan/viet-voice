"""Tách câu cho TTS: không cắt ở số thập phân / viết tắt, gộp câu ngắn, cắt câu quá dài."""
from __future__ import annotations

import re

# viết tắt kết thúc bằng '.' mà phía sau thường là tên riêng (không phải hết câu)
_ABBR = {"tp", "ts", "ths", "pgs", "gs", "bs", "ks", "mr", "mrs", "ms", "dr", "st", "vs", "tt", "nxb", "tq", "q", "p", "đ",
         "vd", "tr", "ông", "cty"}
_END = re.compile(r"([.!?…]+|[;])(?=[\"”’)\]]*\s)|\n+")
MIN_CHARS = 24


def _is_abbr(prefix: str) -> bool:
    m = re.search(r"(\w+)\.*$", prefix)
    if not m:
        return False
    w = m.group(1).lower()
    # chữ cái đơn đứng một mình (tên viết tắt: "Nguyễn V. A.") hoặc trong danh sách
    return w in _ABBR or (len(w) == 1 and w.isalpha()) or bool(re.fullmatch(r"v\.?v", w))


def _raw_sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in _END.finditer(text):
        end = m.end()
        piece = text[start:end]
        if m.group(0).strip("\n") and m.group(1) and m.group(1)[0] == "." and _is_abbr(text[start:m.start() + 1]):
            continue
        if piece.strip():
            out.append(piece.strip())
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _cut_long(s: str, max_chars: int) -> list[str]:
    """Cắt câu > max_chars ở dấu phẩy/khoảng trắng gần giữa nhất."""
    if len(s) <= max_chars:
        return [s]
    out = []
    while len(s) > max_chars:
        window = s[:max_chars]
        cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
        if cut < max_chars * 0.4:
            cut = window.rfind(" ")
        else:
            cut += 1
        if cut <= 0:
            cut = max_chars
        out.append(s[:cut].strip())
        s = s[cut:].strip()
    if s:
        out.append(s)
    return out


def split_sentences(text: str, max_chars: int = 200) -> list[str]:
    """Văn bản → các đoạn để tổng hợp tuần tự. Câu ngắn (< 24 ký tự) gộp với câu kế nếu không vượt max_chars."""
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []
    pieces: list[str] = []
    for s in _raw_sentences(text):
        pieces.extend(_cut_long(s, max_chars))
    merged: list[str] = []
    carry = ""
    for p in pieces:
        cur = f"{carry} {p}".strip() if carry else p
        if len(cur) > max_chars and carry:      # gộp sẽ vượt giới hạn: đẩy phần đang giữ đi trước
            merged.append(carry)
            cur = p
        if len(cur) < MIN_CHARS:
            carry = cur
            continue
        merged.append(cur)
        carry = ""
    if carry:
        if merged and len(merged[-1]) + 1 + len(carry) <= max_chars:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return merged
