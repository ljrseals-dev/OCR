"""Historical-spelling variant groups (first-class input to search)."""
from __future__ import annotations
import re
import unicodedata


def fold(s: str) -> str:
    """Lowercase, strip accents, map long s, drop non-word edges."""
    s = unicodedata.normalize("NFKD", s.replace("\u017f", "s")).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w\s'-]", " ", s)


class VariantMap:
    def __init__(self, groups: list[set[str]] | None = None):
        self._index: dict[str, set[str]] = {}
        for g in groups or []:
            self.add_group(g)

    def add_group(self, words) -> None:
        g = {fold(w).strip() for w in words if w.strip()}
        merged = set(g)
        for w in g:
            merged |= self._index.get(w, set())
        for w in merged:
            self._index[w] = merged

    @classmethod
    def load(cls, path: str) -> "VariantMap":
        vm = cls()
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                vm.add_group(line.rstrip("\n").split("\t"))
        return vm

    def expand(self, word: str) -> set[str]:
        w = fold(word).strip()
        return set(self._index.get(w, {w}))
