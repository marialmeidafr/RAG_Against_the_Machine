from abc import ABC, abstractmethod

from pydantic import BaseModel, model_validator

from src.chunking.split import split_region

MAX_CHUNK_SIZE = 2000


class Chunk(BaseModel):
    """A contiguous slice of a file.

    Invariant: original_text[start:end] == text
    """

    file_path: str
    start: int
    end: int
    text: str

    @model_validator(mode="after")
    def chunk_validate(self) -> "Chunk":
        """Check that the offsets are ordered and match the text length."""
        if self.end <= self.start:
            raise ValueError("start must be smaller than end")
        if self.end - self.start != len(self.text):
            raise ValueError("text length does not match end - start")
        return self


class Chunker(ABC):
    """Base class: subclasses only say WHERE a cut is allowed."""

    def __init__(self, max_chunk_size: int = MAX_CHUNK_SIZE) -> None:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than 0")
        if max_chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size cannot be greater than {MAX_CHUNK_SIZE}"
            )
        self.max_chunk_size = max_chunk_size

    @abstractmethod
    def boundaries(self, text: str) -> list[int]:
        """Offsets (0 < x < len(text)) where a new chunk may start."""

    def chunk(self, file_path: str, text: str) -> list[Chunk]:
        """Split a file into chunks that respect the size limit.

        Args:
            file_path: Path stored in every chunk (as in the corpus).
            text: Full content of the file.

        Returns:
            The non-blank chunks, in file order.
        """
        text_len = len(text)
        valid_boundaries = [b for b in self.boundaries(text)
                            if 0 < b < text_len]
        cuts = sorted(set([0, text_len] + valid_boundaries))
        raw_segments = list(zip(cuts, cuts[1:]))

        # Glue consecutive segments while they fit in max_chunk_size.
        merged_segments: list[tuple[int, int]] = []
        if raw_segments:
            curr_start, curr_end = raw_segments[0]
            for seg_start, seg_end in raw_segments[1:]:
                if seg_end - curr_start <= self.max_chunk_size:
                    curr_end = seg_end
                else:
                    merged_segments.append((curr_start, curr_end))
                    curr_start, curr_end = seg_start, seg_end
            merged_segments.append((curr_start, curr_end))

        chunks: list[Chunk] = []
        for seg_start, seg_end in merged_segments:
            sub_pieces = split_region(text, seg_start,
                                      seg_end, self.max_chunk_size)
            for a, b in sub_pieces:
                piece_text = text[a:b]
                if not piece_text.strip():
                    continue
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        start=a,
                        end=b,
                        text=piece_text,
                    )
                )
        return chunks
