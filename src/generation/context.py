from pathlib import Path

from pydantic import BaseModel

from src.models import MinimalSource
from src.retrieval.corpus import read_file


class SourceText(BaseModel):
    """A retrieved source together with the text it covers."""

    source: MinimalSource
    text: str


class SourceReader:
    """Turn source locations back into text, reading each file once.

    Search results only store (file_path, start, end), so the text given
    to the model is read from the corpus itself. That keeps answer_dataset
    independent from the index: any valid search results file works.
    """

    def __init__(self) -> None:
        self._files: dict[str, str | None] = {}

    def read(self, source: MinimalSource) -> SourceText | None:
        """Return the text of a source, or None if it cannot be read."""
        if source.file_path not in self._files:
            self._files[source.file_path] = read_file(Path(source.file_path))
        content = self._files[source.file_path]
        if content is None:
            return None
        text = content[source.first_character_index:
                       source.last_character_index]
        if not text.strip():
            return None
        return SourceText(source=source, text=text)

    def read_all(self, sources: list[MinimalSource]) -> list[SourceText]:
        """Read every source, silently dropping the unreadable ones."""
        texts = (self.read(source) for source in sources)
        return [text for text in texts if text is not None]
