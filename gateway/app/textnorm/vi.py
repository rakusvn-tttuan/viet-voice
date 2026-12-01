"""Chuẩn hoá văn bản tiếng Việt trước khi đưa vào TTS.

normalize_vi("VN-Index tăng 12,5 điểm") -> "vi en in đếch tăng mười hai phẩy năm điểm"

Thứ tự: dọn rác (URL, markdown, emoji) → ngày → giờ → số điện thoại → số/tiền/% → viết tắt/ký hiệu →
từ điển (lexicon.tsv: từ tiếng Anh, viết tắt) → gọn khoảng trắng.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

LEXICON_FILE = Path(__file__).with_name("lexicon.tsv")

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
LETTERS = {  # tên chữ cái kiểu tiếng Anh (cách đọc viết tắt công nghệ: CPU, API…)
    "a": "ây", "b": "bi", "c": "xi", "d": "đi", "e": "i", "f": "ép", "g": "gi", "h": "ết", "i": "ai",
    "j": "giây", "k": "kây", "l": "eo", "m": "em", "n": "en", "o": "âu", "p": "pi", "q": "kiu", "r": "a",
    "s": "ét", "t": "ti", "u": "diu", "v": "vi", "w": "đắp liu", "x": "ích", "y": "quai", "z": "di",
}
WEEKDAY = {"2": "hai", "3": "ba", "4": "tư", "5": "năm", "6": "sáu", "7": "bảy"}


# ---------------------------------------------------------------- số
def _read3(n: int, full: bool) -> str:
    h, t, u = n // 100, n // 10 % 10, n % 10
    parts: list[str] = []
    if h or full:
        parts.append(f"{DIGITS[h]} trăm")
    if t > 1:
        parts.append(f"{DIGITS[t]} mươi")
        parts.append("mốt" if u == 1 else "lăm" if u == 5 else DIGITS[u] if u else "")
    elif t == 1:
        parts.append("mười")
        parts.append("lăm" if u == 5 else DIGITS[u] if u else "")
    elif u:
        if h or full:
            parts.append("linh")
        parts.append(DIGITS[u])
    return " ".join(p for p in parts if p)


def read_int(n: int) -> str:
    """Số nguyên không âm → chữ. 1005 → 'một nghìn không trăm linh năm'."""
    if n == 0:
        return "không"
    if n >= 10 ** 9:
        top, rest = divmod(n, 10 ** 9)
        s = f"{read_int(top)} tỷ"
        return f"{s} {_read_below_ty(rest)}" if rest else s
    return _read_below_ty(n)


def _read_below_ty(n: int) -> str:
    names = ["", "nghìn", "triệu"]
    groups = [(n // 10 ** (3 * i)) % 1000 for i in range(3)]
    parts, started = [], False
    for i in (2, 1, 0):
        g = groups[i]
        if g == 0:
            continue
        parts.append(f"{_read3(g, started)} {names[i]}".strip())
        started = True
    return " ".join(parts)


def read_digits(s: str) -> str:
    return " ".join(DIGITS[int(c)] for c in s if c.isdigit())


def read_number(s: str) -> str:
    """Chuỗi chữ số thuần: số nguyên, hoặc đọc từng chữ số nếu có số 0 đứng đầu / quá dài."""
    s = s.strip()
    if len(s) > 1 and s[0] == "0" or len(s) > 15:
        return read_digits(s)
    return read_int(int(s))


def read_decimal(int_part: str, frac: str, sep: str) -> str:
    """12,5 → 'mười hai phẩy năm'. Phần thập phân ≤ 2 chữ số, không bắt đầu bằng 0 → đọc như số."""
    ip = read_number(int_part.replace(".", "").replace(",", ""))
    fp = read_int(int(frac)) if len(frac) <= 2 and not frac.startswith("0") else read_digits(frac)
    return f"{ip} {sep} {fp}"


def _month(m: int) -> str:
    return "tư" if m == 4 else read_int(m)


def _year(y: str) -> str:
    n = int(y)
    if len(y) == 2:
        n += 2000 if n <= 69 else 1900
    return read_int(n)


# ---------------------------------------------------------------- lexicon
@lru_cache(maxsize=1)
def _lexicon() -> tuple[dict[str, str], dict[str, str]]:
    """(không phân biệt hoa/thường, phân biệt hoa/thường). Khoá toàn chữ hoa (≥ 2 ký tự) là phân biệt."""
    ci: dict[str, str] = {}
    cs: dict[str, str] = {}
    if LEXICON_FILE.exists():
        for line in LEXICON_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "\t" not in line:
                continue
            k, v = line.split("\t", 1)
            k, v = k.strip(), v.strip()
            if len(k) >= 2 and k.isupper():
                cs[k] = v
            else:
                ci[k.lower()] = v
    return ci, cs


def _spell(tok: str) -> str:
    return " ".join(LETTERS[c] for c in tok.lower() if c in LETTERS)


def _lookup(tok: str) -> str | None:
    ci, cs = _lexicon()
    if tok in cs:
        return cs[tok]
    low = tok.lower()
    if low in ci:
        return ci[low]
    for suf in ("s", "es"):             # builds → bin
        if low.endswith(suf) and len(low) > len(suf) + 2 and low[:-len(suf)] in ci:
            return ci[low[:-len(suf)]]
    return None


def _read_part(tok: str) -> str:
    r = _lookup(tok)
    if r is not None:
        return r
    if tok.isalpha() and tok.isupper() and 2 <= len(tok) <= 5:
        return _spell(tok)
    return tok


_TOKEN = re.compile(r"\w[\w'’]*(?:[-.]\w[\w'’]*)*")


def _word(m: re.Match) -> str:
    tok = m.group(0)
    if not tok.isascii():
        return _lexicon()[1].get(tok, tok)      # SĐT, UBND…
    r = _lookup(tok)
    if r is not None:
        return r
    if re.search(r"[-.]", tok):
        return " ".join(_read_part(p) for p in re.split(r"[-.]", tok) if p)
    return _read_part(tok)


# ---------------------------------------------------------------- các bước
_EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿️‍⭐⬆↔-↪]")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")

_ABBR = [  # (regex, thay thế) – có dấu chấm nên xử lý trước tách token
    (r"\bTP\.?\s?HCM\b|\bTPHCM\b|\bTp\.?\s?HCM\b", "Thành phố Hồ Chí Minh"),
    (r"\bTP\.\s", "thành phố "), (r"\bTS\.\s", "tiến sĩ "), (r"\bThS\.\s", "thạc sĩ "),
    (r"\bPGS\.\s", "phó giáo sư "), (r"\bGS\.\s", "giáo sư "), (r"\bBS\.\s", "bác sĩ "),
    (r"\bKS\.\s", "kỹ sư "), (r"\bMr\.\s", "mít tơ "), (r"\bMs\.\s", "mít "), (r"\bDr\.\s", "đốc tơ "),
    (r"\bv\.v\.?", "vân vân"), (r"\bvd:", "ví dụ:"), (r"\bVD:", "ví dụ:"),
    (r"\bkm/h\b", "ki lô mét trên giờ"), (r"\bm/s\b", "mét trên giây"),
    (r"°\s?C\b", " độ xê"), (r"°\s?F\b", " độ ép"), (r"\bm[²2]\b", "mét vuông"), (r"\bkm[²2]\b", "ki lô mét vuông"),
    (r"\bm[³3]\b", "mét khối"),
]


def _clean(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = _URL.sub(" liên kết ", t)
    t = _EMAIL.sub(" địa chỉ thư điện tử ", t)
    t = _EMOJI.sub(" ", t)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"[*_`~^|\\#]+", " ", t)
    t = t.replace("…", "...").replace("–", "-").replace("—", " - ")
    return t


def _prev_word(s: str, pos: int) -> str:
    m = re.search(r"(\w+)\W*$", s[:pos])
    return m.group(1).lower() if m else ""


def _dates(t: str) -> str:
    def full(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        pre = "" if _prev_word(m.string, m.start()) == "ngày" else "ngày "
        return f"{pre}{read_int(d)} tháng {_month(mo)} năm {_year(y)}"

    t = re.sub(r"(?<![\d/.-])(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?![\d])", full, t)
    t = re.sub(r"(?<![\d/.-])(\d{1,2})/(\d{1,2})/(\d{2})(?![\d/])", full, t)

    def my(m: re.Match) -> str:
        mo = int(m.group(1))
        return f"tháng {_month(mo)} năm {read_int(int(m.group(2)))}" if 1 <= mo <= 12 else m.group(0)

    t = re.sub(r"(?<![\d/])(\d{1,2})/(\d{4})(?![\d/])", my, t)

    def dm(m: re.Match) -> str:
        d, mo = int(m.group(2)), int(m.group(3))
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        return f"{m.group(1)}{read_int(d)} tháng {_month(mo)}"

    return re.sub(r"(\bngày\s+)(\d{1,2})/(\d{1,2})(?![\d/])", dm, t, flags=re.I)


def _times(t: str) -> str:
    def hms(m: re.Match) -> str:
        h, mi, s = int(m.group(1)), int(m.group(2)), m.group(3)
        if h > 23 or mi > 59 or (s and int(s) > 59):
            return m.group(0)
        out = f"{read_int(h)} giờ"
        if mi:
            out += f" {_read_min(mi)} phút"
        if s and int(s):
            out += f" {read_int(int(s))} giây"
        return out

    t = re.sub(r"(?<![\d:.])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])", hms, t)

    def hh(m: re.Match) -> str:
        h, mi = int(m.group(1)), m.group(2)
        if h > 24 or (mi and int(mi) > 59):
            return m.group(0)
        out = f"{read_int(h)} giờ"
        if mi and int(mi):
            out += f" {_read_min(int(mi))}"
        return out

    return re.sub(r"(?<![\w.,])(\d{1,2})h(\d{2})?(?![\w])", hh, t)


def _read_min(m: int) -> str:
    return f"linh {DIGITS[m]}" if m < 10 else read_int(m)


_CUR_AFTER = r"(?:\s?(đồng|đ|₫|vnđ|vnd))?"


def _numbers(t: str) -> str:
    # số điện thoại / mã bắt đầu bằng 0: đọc từng chữ số
    t = re.sub(r"(?<![\d.,])0\d{8,10}(?![\d])", lambda m: read_digits(m.group(0)), t)
    t = re.sub(r"(?<![\d.,])\+84[\s.]?(\d{2,3})[\s.]?(\d{3})[\s.]?(\d{3,4})(?!\d)",
               lambda m: "cộng tám bốn " + read_digits("".join(m.groups())), t)
    # thứ 2..7
    t = re.sub(r"\b([Tt]hứ)\s+([2-7])\b", lambda m: f"{m.group(1)} {WEEKDAY[m.group(2)]}", t)
    # phiên bản / IP: 3.12.1
    t = re.sub(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w])",
               lambda m: m.group(0) if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", m.group(0))
               else " chấm ".join(read_number(p) for p in m.group(0).split(".")), t)
    # phân số 1/2 (ngày/tháng đã xử lý ở _dates)
    t = re.sub(r"(?<![\d/])(\d{1,3})/(\d{1,3})(?![\d/])", r"\1 phần \2", t)
    # khoảng: 5-10, 2024-2025
    t = re.sub(r"(?<=\d)\s?-\s?(?=\d)", " đến ", t)
    # số âm / dương
    t = re.sub(r"(?<![\w)])-(?=\d)", "âm ", t)
    t = re.sub(r"(?<![\w)])\+(?=\d)", "cộng ", t)

    pat = re.compile(
        r"(?<![\w.,])(?P<cur>[$€£])?(?P<int>\d{1,3}(?:\.\d{3})+|\d{1,3}(?:,\d{3}){2,}|\d+)"
        r"(?:(?P<sep>[,.])(?P<frac>\d+))?"
        r"(?:\s?(?P<pct>%)|\s?(?P<k>k|tr)(?![\w])|\s?(?P<vnd>đồng|₫|đ|vnđ|vnd|VNĐ|VND)(?![\w])|(?P<L>[A-Z])(?![\w]))?")

    def num(m: re.Match) -> str:
        ip, sep, frac = m.group("int"), m.group("sep"), m.group("frac")
        thousands = bool(re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", ip))
        if thousands:
            ip = ip.replace(",", "")
        if frac is not None:
            if sep == "." and "." in ip:                             # 1.234.567.5 – hiếm: để nguyên
                return m.group(0)
            body = read_decimal(ip, frac, "phẩy" if sep == "," else "chấm")
        else:
            body = read_number(ip.replace(".", ""))
        tail = ""
        if m.group("pct"):
            tail = "phần trăm"
        elif m.group("k"):
            tail = "nghìn" if m.group("k").lower() == "k" else "triệu"
        elif m.group("vnd"):
            tail = "đồng"
        elif m.group("L"):
            tail = LETTERS[m.group("L").lower()]
        cur = {"$": "đô la", "€": "ơ rô", "£": "bảng Anh"}.get(m.group("cur") or "", "")
        return f" {body} {tail or cur} " if (tail or cur) else f" {body} "

    return pat.sub(num, t)


_SYMBOLS = [
    (r"\s&\s|&", " và "), (r"@", " a còng "), (r"\s=\s|=", " bằng "), (r"≥", " lớn hơn hoặc bằng "),
    (r"≤", " nhỏ hơn hoặc bằng "), (r"→|->|=>", ", "), (r"\s\+\s", " cộng "), (r"×", " nhân "),
    (r"(?<=\w)\s?/\s?(?=\w)", " "),
    (r"[()\[\]{}<>]", ", "), (r"[\"“”«»]", " "), (r"\s-\s", ", "),
    (r"%", " phần trăm "), (r"\$", " đô la "), (r"₫", " đồng "),
]


def normalize_vi(text: str) -> str:
    """Văn bản bất kỳ → văn bản chỉ gồm chữ tiếng Việt có thể đọc được."""
    if not text:
        return ""
    t = _clean(text)
    for rx, rep in _ABBR:
        t = re.sub(rx, rep, t)
    t = _dates(t)
    t = _times(t)
    # tách chữ-số dính nhau (Qwen3 → Qwen 3) trừ khi đứng sau số (5GB, 9h30 đã xử lý)
    t = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", t)
    t = _numbers(t)
    for rx, rep in _SYMBOLS:
        t = re.sub(rx, rep, t)
    t = _TOKEN.sub(_word, t)
    t = re.sub(r"(?<=\w)-\s*(?=\w)", " ", t)
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return t
