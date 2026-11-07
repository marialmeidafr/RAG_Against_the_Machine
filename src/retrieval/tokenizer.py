import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOPWORDS = frozenset({
    "the", "a", "is", "how", "what", "does", "which", "when", "do", "in",
    "of", "to", "for", "and", "or", "with", "this", "that", "are", "be",
    "has", "have", "if"
})


def _keep(token: str) -> bool:
    """Tell whether a lowercase token is worth indexing.

    A token is kept when it has at least 2 characters, is not a
    stopword and contains at least one letter or digit (so "__" is out).
    """
    return (
        len(token) >= 2
        and token not in _STOPWORDS
        and any(c.isalnum() for c in token)
    )


def tokenize(text: str) -> list[str]:
    """Lowercase identifiers and also split them into sub-words.

    "max_chunk_size" -> max_chunk_size, max, chunk, size
    "getHTTPServer"  -> gethttpserver, get, http, server
    "__init__"       -> __init__, init

    Stopwords, 1-character tokens and pure-underscore tokens are dropped.
    Repetitions are kept: BM25 needs the term frequency.
    """
    tokens_list: list[str] = []
    for word in _WORD.findall(text):
        full = word.lower()
        if _keep(full):
            tokens_list.append(full)
        parts = [part.lower() for part in _PARTS.findall(word)]
        if parts != [full]:
            tokens_list.extend(part for part in parts if _keep(part))
    return tokens_list
