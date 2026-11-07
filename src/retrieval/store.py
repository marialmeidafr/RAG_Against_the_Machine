import os
import pickle
from pathlib import Path
from pydantic import BaseModel
from src.chunking.base import Chunk, Chunker


class IndexLoadError(Exception):
    """Raised when a saved index is missing, corrupted or outdated."""


class FileEntry(BaseModel):
    """Metadata record for a single indexed file
    to support incremental updates."""

    file_path: str
    mtime: float
    size: int
    chunk_ids: list[int]


class ChunkStore:
    """Manages chunks and file metadata with stable IDs using
    a dictionary backend."""

    FORMAT_VERSION = 1
    FILE_NAME = "store.pkl"

    def __init__(self, max_chunk_size: int = 2000) -> None:
        self.format_version = self.FORMAT_VERSION
        self.max_chunk_size = max_chunk_size
        self.chunks: dict[int, Chunk] = {}
        self.files: dict[str, FileEntry] = {}
        self.next_id: int = 0

    def add_file(
        self,
        path: str,
        text: str,
        chunker: Chunker,
        stat: os.stat_result,
    ) -> list[int]:
        """Chunk a file, assign stable IDs, register its FileEntry,
        and return new chunk IDs.

        Raises:
            ValueError: If the chunker was built with another
                max_chunk_size than this store.
        """
        if chunker.max_chunk_size != self.max_chunk_size:
            raise ValueError(
                f"chunker max_chunk_size ({chunker.max_chunk_size}) does "
                f"not match the store ({self.max_chunk_size})"
            )
        if path in self.files:
            self.remove_file(path)

        raw_chunks = chunker.chunk(path, text)
        new_chunk_ids: list[int] = []

        for raw_chunk in raw_chunks:
            chunk_id = self.next_id
            self.next_id += 1

            self.chunks[chunk_id] = raw_chunk
            new_chunk_ids.append(chunk_id)

        self.files[path] = FileEntry(
            file_path=path,
            mtime=stat.st_mtime,
            size=stat.st_size,
            chunk_ids=new_chunk_ids,
        )
        return new_chunk_ids

    def remove_file(self, path: str) -> list[int]:
        """Remove a file and its associated chunks,
        returning the removed chunk IDs."""
        if path not in self.files:
            return []

        entry = self.files.pop(path)
        removed_ids = entry.chunk_ids
        for chunk_id in removed_ids:
            self.chunks.pop(chunk_id, None)

        return removed_ids

    def save(self, directory: Path | str) -> None:
        """Atomically serialize the ChunkStore to disk using pickle
        and a temporary file."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        store_path = directory / self.FILE_NAME
        temp_path = store_path.with_suffix(store_path.suffix + ".tmp")

        with open(temp_path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

        temp_path.replace(store_path)

    @classmethod
    def load(cls, directory: Path | str) -> "ChunkStore":
        """Load a ChunkStore instance from disk.

        Raises:
            IndexLoadError: If the file is missing, unreadable, not a
                ChunkStore or saved with another FORMAT_VERSION.
        """
        store_path = Path(directory) / cls.FILE_NAME

        try:
            with open(store_path, "rb") as f:
                obj = pickle.load(f)
        except FileNotFoundError:
            raise IndexLoadError(
                f"no index found at {store_path}, run `index` first"
            ) from None
        except (OSError, pickle.UnpicklingError, EOFError,
                AttributeError, ImportError, IndexError) as e:
            raise IndexLoadError(
                f"index at {store_path} is corrupted ({e}), "
                "run `index` again"
            ) from None

        if not isinstance(obj, cls):
            raise IndexLoadError(f"{store_path} does not contain an index")
        if getattr(obj, "format_version", None) != cls.FORMAT_VERSION:
            raise IndexLoadError(
                f"index at {store_path} is outdated, run `index` again"
            )
        return obj
