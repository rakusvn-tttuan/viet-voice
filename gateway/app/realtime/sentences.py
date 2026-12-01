"""Incremental sentence splitter for streamed LLM output (so TTS can start before the LLM finishes)."""
from __future__ import annotations

import re

_MARKUP = re.compile(r"[*_#`~>|]+")
_LIST = re.compile(r"^\s*(?:[-•]|\d+[.)])\s+", re.M)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def clean_for_speech(text: str) -> str:
    text = _LIST.sub("", text)
    text = _EMOJI.sub("", _MARKUP.sub("", text))
    return re.sub(r"\s+", " ", text).strip()


class SentenceBuffer:
    """push(delta) -> finished sentences. Rules:
    - '!' '?' '…' and newlines end a sentence at once; '.' needs one more char (not a digit: 12.5) to be sure;
    - sentences shorter than ``min_chars`` are merged into the next one;
    - the first sentence may also break at ',' ';' ':' once it has ``first_clause_chars`` (lower time-to-first-audio);
    - anything longer than ``max_chars`` breaks at the last comma or space.
    """

    def __init__(self, min_chars: int = 14, max_chars: int = 160, first_clause_chars: int = 28):
        self.buf = ""
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.first_clause_chars = first_clause_chars
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            sent, self.buf = self.buf[:cut], self.buf[cut:]
            sent = clean_for_speech(sent)
            if sent:
                out.append(sent)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        s, self.buf = clean_for_speech(self.buf), ""
        if s:
            self.emitted += 1
            return [s]
        return []

    def _find_cut(self) -> int | None:
        b = self.buf
        n = len(b)
        for i, ch in enumerate(b):
            if i + 1 < self.min_chars:
                continue
            if ch in "!?…\n":
                # swallow trailing closing punctuation / repeated marks ("?!", "...")
                j = i + 1
                while j < n and b[j] in "!?….\"')":
                    j += 1
                if j == n and ch != "\n":
                    return j      # '!' '?' at the very end: safe to emit
                return j
            if ch == ".":
                if i + 1 >= n:
                    return None   # wait: could be "12." + "5" or "..."
                nxt = b[i + 1]
                if nxt.isspace() or nxt in "\"')":
                    # skip abbreviations like "TP. HCM" / "Mr. X": previous token short & capitalised
                    tok = re.search(r"(\S+)\.$", b[: i + 1])
                    if tok and len(tok.group(1)) <= 2 and tok.group(1)[0].isupper() and i + 2 < n and b[i + 2:].lstrip()[:1].isupper():
                        continue
                    return i + 1
            if self.emitted == 0 and ch in ",;:" and i + 1 >= self.first_clause_chars:
                return i + 1
        if n > self.max_chars:
            k = max(b.rfind(",", 0, self.max_chars), b.rfind(" ", 0, self.max_chars))
            return k + 1 if k > self.min_chars else self.max_chars
        return None
