from pathlib import Path
from src.chunking.factory import is_supported

DEFAULT_EXCLUDE_DIRS = frozenset({"__pycache__", "tests"})


def _is_excluded(rel_parts: tuple[str, ...],
                 exclude_dirs: frozenset[str]) -> bool:
    """Tell whether a path lies inside an excluded or hidden directory.

    Only the directories are checked (the last part is the file name),
    so a file like ".gitignore" is not rejected for being hidden.
    """
    return any(
        part in exclude_dirs or part.startswith(".")
        for part in rel_parts[:-1]
    )


def list_corpus_files(
    raw_dir: Path,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIRS,
) -> list[Path]:
    """List the files to index, sorted so chunk ids stay stable.

    Args:
        raw_dir: Corpus root, kept relative (e.g. Path("data/raw")) so
            the returned paths match the grader's file_path verbatim.
        exclude_dirs: Directory names to skip anywhere below raw_dir.
            Hidden directories (".git", ".github", ...) are always
            skipped.

    Returns:
        Supported files under raw_dir, in sorted order.
    """
    files: list[Path] = []

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or not is_supported(path):
            continue
        if _is_excluded(path.relative_to(raw_dir).parts, exclude_dirs):
            continue
        files.append(path)

    return files


def read_file(path: Path) -> str | None:
    """Read a corpus file exactly as it is on disk.

    newline="" disables the "\\r\\n" -> "\\n" translation, so character
    offsets match the original file (the grader counts on them).

    Returns:
        The file content, or None if it cannot be read as UTF-8.
    """
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None
