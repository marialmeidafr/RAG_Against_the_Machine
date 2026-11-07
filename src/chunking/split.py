"""Generic helpers shared by every chunker."""

SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ")


def line_starts(text: str) -> list[int]:
    """Return the offset where each line begins.
    result[i] is the character offset where
    line i+1 (1-based) begins.
    """

    starts = [0]
    position = 0
    while True:
        position = text.find("\n", position)
        if position == -1:
            break
        position += 1
        starts.append(position)
    return starts


def split_region(
    text: str,
    start: int,
    end: int,
    max_size: int,
    separators: tuple[str, ...] = SEPARATORS,
) -> list[tuple[int, int]]:
    """Cut text[start:end] into (a, b) pieces with b - a <= max_size.
    Pieces are contiguous: each one begins where the previous ended.
    """

    if max_size <= 0:
        raise ValueError("max_size must be positive")
    if end <= start:
        return []
    if end - start <= max_size:
        return [(start, end)]

    pieces: list[tuple[int, int]] = []
    current = start

    while current < end:
        if end - current <= max_size:
            pieces.append((current, end))
            break

        limit = current + max_size
        cut = -1

        for sep in separators:
            sep_index = text.rfind(sep, current, limit)
            if sep_index > current:
                cut = sep_index + len(sep)
                break

        if cut <= current:
            cut = limit

        pieces.append((current, cut))
        current = cut
    return pieces
