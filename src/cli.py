import sys
import time
from pathlib import Path
from typing import Any, TypeVar
from pydantic import BaseModel, ValidationError
from tqdm import tqdm
from src.chunking.base import MAX_CHUNK_SIZE
from src.evaluation import recall_at_k
from src.generation.context import SourceReader
from src.generation.generator import (DEFAULT_MODEL, AnswerGenerator,
                                      GenerationError)
from src.models import (MinimalAnswer, RagDataset, StudentSearchResults,
                        StudentSearchResultsAndAnswer)
from src.retrieval.indexer import IndexBuildError, build_index
from src.retrieval.store import IndexLoadError
from src.service import RagService

ModelT = TypeVar("ModelT", bound=BaseModel)


def _error(message: str) -> None:
    """Print an error message to stderr."""
    print(f"Error: {message}", file=sys.stderr)


def _valid_int(value: Any, name: str, low: int, high: int | None) -> bool:
    """Check that a CLI value is an int in [low, high] (high=None: no cap).

    Fire may hand us a str, float or bool when the user types something
    odd, so the type is checked too.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        _error(f"--{name} must be an integer, got {value!r}")
        return False
    if value < low or (high is not None and value > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        _error(f"--{name} must be in {bound}, got {value}")
        return False
    return True


def _valid_query(query: Any) -> bool:
    """Check that the query is a non-blank string."""
    if not isinstance(query, str) or not query.strip():
        _error("query must be a non-empty string")
        return False
    return True


def _valid_path(value: Any, name: str) -> bool:
    """Check that a path argument is a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        _error(f"--{name} must be a non-empty path")
        return False
    return True


def _load_json(path: str, model: type[ModelT]) -> ModelT | None:
    """Read a JSON file and validate it against a pydantic model.

    Returns:
        The parsed model, or None (after printing why) on any failure.
    """
    try:
        with open(path, encoding="utf-8") as f:
            return model.model_validate_json(f.read())
    except FileNotFoundError:
        _error(f"file not found: {path}")
    except IsADirectoryError:
        _error(f"expected a file, got a directory: {path}")
    except (OSError, UnicodeDecodeError) as e:
        _error(f"cannot read {path}: {e}")
    except ValidationError as e:
        _error(f"{path} is not a valid {model.__name__} "
               f"({e.error_count()} errors)")
    return None


def _prepare_output(save_directory: str, input_path: str) -> Path | None:
    """Create save_directory and return the output file path.

    The output keeps the input file name, so results from different
    datasets never overwrite each other.
    """
    try:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _error(f"cannot create {save_directory}: {e}")
        return None
    return out_dir / Path(input_path).name


def _save_json(path: Path, model: BaseModel) -> bool:
    """Write a pydantic model as indented JSON; False (and why) on error."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(model.model_dump_json(indent=2))
    except OSError as e:
        _error(f"cannot write {path}: {e}")
        return False
    return True


def _valid_generation(max_context_tokens: Any, max_new_tokens: Any,
                      model_name: Any) -> bool:
    """Check the options shared by answer and answer_dataset."""
    return (_valid_int(max_context_tokens, "max_context_tokens", 1, None)
            and _valid_int(max_new_tokens, "max_new_tokens", 1, None)
            and _valid_path(model_name, "model_name"))


class RagCLI:
    """Command-line interface for the RAG pipeline."""

    def index(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
    ) -> None:
        """Ingest raw_dir and build the index under processed_dir.

        Args:
            max_chunk_size: Maximum chunk length in characters.
            raw_dir: Corpus root to index.
            processed_dir: Where the index files are written.
        """
        if (not _valid_int(max_chunk_size, "max_chunk_size",
                           1, MAX_CHUNK_SIZE)
                or not _valid_path(raw_dir, "raw_dir")
                or not _valid_path(processed_dir, "processed_dir")):
            return
        start = time.perf_counter()
        try:
            store, _ = build_index(Path(raw_dir), Path(processed_dir),
                                   max_chunk_size)
        except IndexBuildError as e:
            _error(str(e))
            return
        except OSError as e:
            _error(f"cannot write the index to {processed_dir}: {e}")
            return
        print(f"Ingestion complete! Indexed {len(store.chunks)} chunks "
              f"under {processed_dir}/ in "
              f"{time.perf_counter() - start:.1f}s")

    def search(
        self,
        query: str,
        k: int = 10,
        processed_dir: str = "data/processed",
    ) -> None:
        """Print the top-k sources for a single query.

        Args:
            query: The question to search for.
            k: Number of sources to return.
            processed_dir: Where the index was built.
        """
        if (not _valid_query(query) or not _valid_int(k, "k", 1, None)
                or not _valid_path(processed_dir, "processed_dir")):
            return
        try:
            sources = RagService(processed_dir).search(query, k)
        except IndexLoadError as e:
            _error(str(e))
            return
        if not sources:
            print("No matching source found.")
        for source in sources:
            print(f"{source.file_path} [{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
        processed_dir: str = "data/processed",
    ) -> None:
        """Run search over a whole dataset and save StudentSearchResults.

        Args:
            dataset_path: JSON file following the RagDataset model.
            k: Number of sources per question.
            save_directory: Where the StudentSearchResults JSON goes.
            processed_dir: Where the index was built.
        """
        if (not _valid_int(k, "k", 1, None)
                or not _valid_path(dataset_path, "dataset_path")
                or not _valid_path(save_directory, "save_directory")
                or not _valid_path(processed_dir, "processed_dir")):
            return
        dataset = _load_json(dataset_path, RagDataset)
        if dataset is None:
            return
        print(f"Loaded {len(dataset.rag_questions)} questions "
              f"from {dataset_path}")
        start = time.perf_counter()
        try:
            results = RagService(processed_dir).search_dataset(dataset, k)
        except IndexLoadError as e:
            _error(str(e))
            return
        print(f"Searched {len(results.search_results)} questions in "
              f"{time.perf_counter() - start:.1f}s")
        out_file = _prepare_output(save_directory, dataset_path)
        if out_file is None or not _save_json(out_file, results):
            return
        print(f"Saved student_search_results to {out_file}")

    def answer(
        self,
        query: str,
        k: int = 10,
        processed_dir: str = "data/processed",
        max_context_tokens: int = 1500,
        max_new_tokens: int = 256,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        """Answer a single query using the retrieved context.

        Args:
            query: The question to answer.
            k: Number of sources retrieved for the model.
            processed_dir: Where the index was built.
            max_context_tokens: Token budget for the retrieved snippets.
            max_new_tokens: Maximum length of the answer in tokens.
            model_name: Hugging Face model used for generation.
        """
        if (not _valid_query(query) or not _valid_int(k, "k", 1, None)
                or not _valid_path(processed_dir, "processed_dir")
                or not _valid_generation(max_context_tokens, max_new_tokens,
                                         model_name)):
            return
        generator = AnswerGenerator(model_name, max_context_tokens,
                                    max_new_tokens)
        try:
            sources, answer = RagService(processed_dir).answer(
                query, k, generator)
        except (IndexLoadError, GenerationError) as e:
            _error(str(e))
            return
        print(answer)
        print("\nSources:")
        for source in sources:
            print(f"  {source.file_path} [{source.first_character_index}:"
                  f"{source.last_character_index}]")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        max_context_tokens: int = 1500,
        max_new_tokens: int = 256,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        """Generate answers for a dataset of search results.

        Args:
            student_search_results_path: Output of search_dataset.
            save_directory: Where the StudentSearchResultsAndAnswer goes.
            max_context_tokens: Token budget for the retrieved snippets.
            max_new_tokens: Maximum length of each answer in tokens.
            model_name: Hugging Face model used for generation.
        """
        if (not _valid_path(student_search_results_path,
                            "student_search_results_path")
                or not _valid_path(save_directory, "save_directory")
                or not _valid_generation(max_context_tokens, max_new_tokens,
                                         model_name)):
            return
        results = _load_json(student_search_results_path,
                             StudentSearchResults)
        if results is None:
            return
        out_file = _prepare_output(save_directory,
                                   student_search_results_path)
        if out_file is None:
            return
        total = len(results.search_results)
        print(f"Loaded {total} questions from "
              f"{student_search_results_path}")
        generator = AnswerGenerator(model_name, max_context_tokens,
                                    max_new_tokens)
        reader = SourceReader()
        answers: list[MinimalAnswer] = []
        try:
            for result in tqdm(results.search_results, desc="Answering",
                               unit="question"):
                answer = generator.generate(
                    result.question,
                    reader.read_all(result.retrieved_sources))
                answers.append(MinimalAnswer(
                    **result.model_dump(), answer=answer))
        except GenerationError as e:
            _error(str(e))
            return
        output = StudentSearchResultsAndAnswer(search_results=answers,
                                               k=results.k)
        if not _save_json(out_file, output):
            return
        print(f"Processed {len(answers)} of {total} questions")
        print(f"Saved student_search_results_and_answer to {out_file}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Report recall@k (k=1, 3, 5, 10) against a ground-truth dataset.

        Args:
            student_search_results_path: Output of search_dataset.
            dataset_path: AnsweredQuestions dataset (ground truth).
        """
        if (not _valid_path(student_search_results_path,
                            "student_search_results_path")
                or not _valid_path(dataset_path, "dataset_path")):
            return
        results = _load_json(student_search_results_path,
                             StudentSearchResults)
        truth = _load_json(dataset_path, RagDataset)
        if results is None or truth is None:
            return
        scores, evaluated = recall_at_k(results, truth)
        if evaluated == 0:
            _error(f"{dataset_path} has no question with reference sources")
            return
        print(f"Questions evaluated: {evaluated}")
        for k, score in scores.items():
            print(f"Recall@{k}: {score:.3f} ({score:.1%})")
