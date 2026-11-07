import re

from src.chunking.base import Chunker
from src.chunking.split import line_starts

HEADING = re.compile(r"^[ \t]{0,3}#{1,6}\s")
FENCE = re.compile(r"^([`~]{3,})")


class MarkdownChunker(Chunker):
    """Cut at headings; oversized sections fall back to split_region."""

    def boundaries(self, text: str) -> list[int]:
        """Return the offset of every heading outside fenced code blocks."""
        starts = line_starts(text)
        boundaries_list: list[int] = []

        in_fence = False
        fence_char = ""
        fence_len = 0

        for i, start_offset in enumerate(starts):
            end_offset = starts[i + 1] if i + 1 < len(starts) else len(text)
            line = text[start_offset:end_offset]

            fence_match = FENCE.match(line.strip())
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                continue

            if not in_fence and HEADING.match(line):
                boundaries_list.append(start_offset)

        return boundaries_list
