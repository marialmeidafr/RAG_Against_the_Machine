"""A small persistent key -> JSON value cache."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

MAX_ENTRIES = 10_000


def make_key(*parts: Any) -> str:
    """Hash any JSON-serializable values into a short, stable key."""
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class JsonCache:
    """Remember computed values in memory and in one JSON file.

    The file carries a scope (e.g. the build_id of the index the values
    were computed from). When the scope does not match, the old entries
    are stale and the cache starts empty. A cache is never required: a
    missing, corrupted or unwritable file only means no cache.
    """

    def __init__(self, path: Path | str, scope: str) -> None:
        self.path = Path(path)
        self.scope = scope
        self.hits = 0
        self.misses = 0
        self._entries: dict[str, Any] | None = None
        self._dirty = False

    def _load(self) -> dict[str, Any]:
        """Return the entries, reading the file on first call."""
        if self._entries is None:
            self._entries = {}
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return self._entries
            if (isinstance(data, dict) and data.get("scope") == self.scope
                    and isinstance(data.get("entries"), dict)):
                self._entries = data["entries"]
        return self._entries

    def get(self, key: str) -> Any | None:
        """Return the cached value for key, or None on a miss."""
        value = self._load().get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        """Store a value; it reaches the disk on the next save()."""
        entries = self._load()
        entries[key] = value
        # Dicts keep insertion order: drop the oldest entries first.
        while len(entries) > MAX_ENTRIES:
            del entries[next(iter(entries))]
        self._dirty = True

    def save(self) -> None:
        """Atomically write the entries to disk if something changed."""
        if not self._dirty or self._entries is None:
            return
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump({"scope": self.scope, "entries": self._entries},
                          f, ensure_ascii=False)
            temp_path.replace(self.path)
        except OSError as e:
            print(f"Warning: cannot save cache {self.path}: {e}",
                  file=sys.stderr)
            return
        self._dirty = False
