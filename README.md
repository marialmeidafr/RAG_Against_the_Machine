*This project has been created as part of the 42 curriculum by mariaalm.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) codebase (version 0.10.1).

A language model only knows what it was trained on. Instead of retraining it,
RAG gives it access to an external source at answer time. This project does
that in four stages:

1. **Indexing**: the vLLM repository is split into chunks and stored in a
   BM25 index under `data/processed/`.
2. **Retrieving**: a question is matched against the index and the top-k
   most relevant chunks are returned as source locations (file path and
   character range).
3. **Augmenting**: the best chunks are placed in the model's context, within
   a token budget.
4. **Generating**: `Qwen/Qwen3-0.6B` reads that context and writes an answer
   grounded in it.

Retrieval quality is measured with recall@k. The project reaches 85% recall@5
on the docs questions and 79.8% on the code questions. The subject requires
80% and 50%.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- About 3 GB of free disk space for the dependencies and the model weights.
  The model (`Qwen/Qwen3-0.6B`) is downloaded from Hugging Face on the first
  `answer` or `answer_dataset` run.

PyTorch is installed from the CPU-only wheel index (see `pyproject.toml`). It
is much smaller than the CUDA build and the project is meant to run on a
CPU-only machine.

### Data layout

The data is not in the repository. Put the provided files here before running
anything:

```
data/raw/vllm-0.10.1/                     the vLLM repository (corpus)
data/datasets/UnansweredQuestions/        questions to search and answer
data/datasets/AnsweredQuestions/          the same questions with reference sources
```

The folder must be named exactly `vllm-0.10.1`. The grader compares file
paths verbatim, so any other name makes every result miss.

### Installation

```bash
make install        # runs uv sync
```

### Makefile rules

| Rule | What it does |
|---|---|
| `make install` | Installs the dependencies with `uv sync`. |
| `make run` | Runs the whole pipeline: index, then search and recall for the docs and code datasets, then answer generation for both. |
| `make debug` | Starts the CLI under `pdb`. |
| `make lint` | Runs `flake8 .` and `mypy` with the flags required by the subject. |
| `make lint-strict` | Runs `flake8 .` and `mypy . --strict`. |
| `make test` | Runs the unit tests with pytest. |
| `make serve` | Starts the local HTTP API on port 8000 (`make serve PORT=9000` to change it). |
| `make clean` | Removes caches (`__pycache__`, `.mypy_cache`, `.pytest_cache`). |
| `make fclean` | `clean`, and also removes `.venv`. |

`make run` accepts variables: `make run DATASETS=docs` runs only the docs
questions, `make run K=5` retrieves 5 sources instead of 10.

### Commands

Every command is run as `uv run python -m src <command> [options]`.

| Command | Description |
|---|---|
| `index --max_chunk_size <int>` | Chunks `data/raw/` and saves the index under `data/processed/`. Default and maximum size: 2000 characters. When an index with the same settings exists, only changed files are re-indexed; `--full` rebuilds everything. |
| `search <query> --k <int>` | Prints the top-k sources for one question. |
| `search_dataset --dataset_path <path> --k <int> --save_directory <dir>` | Searches every question of a dataset and writes a `StudentSearchResults` JSON file. |
| `answer <query> --k <int>` | Retrieves the sources for one question and prints the generated answer. |
| `answer_dataset --student_search_results_path <path> --save_directory <dir>` | Generates an answer for every question of a search results file and writes a `StudentSearchResultsAndAnswer` JSON file. |
| `evaluate --student_search_results_path <path> --dataset_path <path>` | Prints recall@1, @3, @5 and @10 against a reference dataset. |
| `serve --host <host> --port <int>` | Serves `/search` and `/answer` over a local HTTP API (bonus). |

Every path is a CLI option. `index`, `search`, `search_dataset`, `answer` and
`serve` also take `--processed_dir`, and `answer`, `answer_dataset` and
`serve` take `--max_context_tokens`, `--max_new_tokens` and `--model_name`.
Results are cached by default: `--nocache` turns the cache off, and
`--cache_dir` (default `data/cache`) sets where answers are cached.

## Example usage

```bash
# 1. Index the corpus
uv run python -m src index --max_chunk_size 2000
# Ingestion complete! Indexed 11044 chunks under data/processed/ in 5.3s

# 2. Search one question
uv run python -m src search "How do I load a LoRA adapter at runtime?" --k 3
# data/raw/vllm-0.10.1/docs/features/lora.md [4075:4695]
# data/raw/vllm-0.10.1/vllm/plugins/lora_resolvers/README.md [0:830]
# data/raw/vllm-0.10.1/docs/features/lora.md [6100:8082]

# 3. Search a whole dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 4. Score it with the provided moulinette
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

# 5. Answer one question
uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?"
# The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.
#
# Sources:
#   data/raw/vllm-0.10.1/docs/features/lora.md [4695:6100]
#   ...

# 6. Answer a whole dataset
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# 7. Re-index after editing a file: only that file is processed
uv run python -m src index
# Incremental update: 0 added, 1 changed, 0 removed, 1250 unchanged
# Ingestion complete! Indexed 11044 chunks under data/processed/ in 0.5s

# 8. Query the system over HTTP
make serve        # in one terminal
curl "http://127.0.0.1:8000/search?query=load+lora+adapter&k=2"
curl -X POST http://127.0.0.1:8000/answer \
  -d '{"query": "What HTTP endpoint loads a LoRA adapter?", "k": 3}'
```

Search results and answers are written under `data/output/`, in a folder
named after the dataset scope (`UnansweredQuestions` or `AnsweredQuestions`).
The public datasets share file names, so this keeps one run from overwriting
another.

## System architecture

```
                 index                         search / search_dataset
data/raw/ ──► corpus.py ──► chunking/ ──► store.py ──┐
              (list files)  (Python or   (chunks +   │
                            Markdown)    offsets)    ├──► data/processed/
                                      └► bm25.py ────┘    store.pkl, bm25.pkl,
                                         (inverted        manifest.json
                                          index)
                                                           │
question ──► service.py ──► bm25.search() ──► top-k chunk ids ──► MinimalSource
                                                                  (file_path,
                                                                   start, end)
                                                                       │
             answer / answer_dataset                                   ▼
generation/context.py ──► generation/prompt.py ──► generation/generator.py ──► answer
(read the text back       (fit the best chunks     (Qwen/Qwen3-0.6B,
 from data/raw/)           in the token budget)     greedy decoding)
```

| Module | Role |
|---|---|
| `src/models.py` | Pydantic models exchanged between the stages (`MinimalSource`, `RagDataset`, `StudentSearchResults`, ...). |
| `src/chunking/` | One chunker per file type. They only decide where a cut is allowed; the base class does the cutting. |
| `src/retrieval/corpus.py` | Lists the files to index and reads them without changing their offsets. |
| `src/retrieval/store.py` | Keeps every chunk with its file path and character range. |
| `src/retrieval/bm25.py` | BM25 inverted index and ranking. |
| `src/retrieval/indexer.py` | Builds, saves and loads the index, and checks the saved parts belong together. |
| `src/service.py` | Loads the index once and runs searches, for one question or a dataset. |
| `src/generation/` | Reads the retrieved text, builds the prompt and runs the model. |
| `src/evaluation.py` | Recall@k, computed the same way as the moulinette. |
| `src/cache.py` | Small persistent cache used for search results and answers (bonus). |
| `src/api.py` | Local HTTP API on top of `RagService` (bonus). |
| `src/cli.py` | Python Fire CLI: validates every argument and turns errors into messages instead of tracebacks. |

Search results only store locations, not text. `answer_dataset` reads the text
back from `data/raw/`, so it works with any valid search results file and
does not need the index.

## Chunking strategy

Python files and Markdown pages do not break apart the same way, so each file
type has its own chunker. A chunker only returns the offsets where a new chunk
may start. The shared base class then:

1. cuts the file at those offsets;
2. glues consecutive pieces back together while they fit in
   `max_chunk_size`, so chunks are as large as allowed but never cross a
   boundary in the middle of a piece;
3. splits any piece that is still too large at the last blank line, then the
   last line break, then the last space before the limit. A hard cut is the
   last resort.

| File type | Chunker | Boundaries |
|---|---|---|
| `.py` | `PythonChunker` | Every function, class and method, found with the `ast` module. Decorators stay with their function. A file that does not parse falls back to size-based splitting. |
| `.md` | `MarkdownChunker` | Every heading (`#` to `######`), except inside fenced code blocks, where a `#` is a comment. |
| `.txt` | `PlainTextChunker` | None: size-based splitting only. |

Every chunk keeps its exact character range in the original file, and
`file[start:end] == chunk.text` is checked by a pydantic validator. Files are
read with `newline=""` so Windows line endings are not converted, which would
shift every offset after them.

Hidden directories, `__pycache__` and `tests` are skipped. The corpus gives
1,251 files and 11,044 chunks with the default size.

## Retrieval method

The retriever is **Okapi BM25** (k1 = 1.5, b = 0.75), implemented from scratch
with an inverted index (`term -> {chunk_id: term frequency}`).

For each query term, a chunk's score grows with how often the term appears in
it, is damped for long chunks, and is weighted by how rare the term is in the
whole corpus (IDF). The top-k chunks are taken with a heap, and ties are
broken by chunk id so results are always the same.

The tokenizer is where most of the recall comes from. Questions and code
rarely use the same words: a question may quote an identifier verbatim
(`max_chunk_size`) or describe it in plain words ("maximum chunk size"). So
every identifier is indexed both whole and split into sub-words:

```
max_chunk_size -> max_chunk_size, max, chunk, size
getHTTPServer  -> gethttpserver, get, http, server
```

Tokens are lowercased, and stopwords and 1-character tokens are dropped.

The file path is also indexed with each chunk, so a question that names a
module ("scheduler", "lora") matches through the path too. Only the BM25
tokens change: the returned offsets still point at the original text.

## Answer generation

`Qwen/Qwen3-0.6B` gets a system prompt that tells it to:

- answer only from the numbered snippets it is given;
- quote function, class, flag and endpoint names exactly as written;
- answer in 2 to 4 sentences;
- say that the context does not answer the question instead of guessing.

Each snippet is shown with its file path and character range. Snippets are
added in rank order until the 1,500-token budget is full, and the first one
that does not fit stops the list, so a weak snippet never pushes out a better
one. The model's thinking mode is turned off, and decoding is greedy with a
small repetition penalty (1.1), so the same question always gets the same
answer.

## Bonus features

Three of the five bonuses are implemented: incremental indexing, caching and
a local HTTP API. Semantic embeddings and hybrid retrieval are not.

### Incremental indexing

When the index already exists and was built with the same settings (chunk
size, corpus root, excluded directories), `index` only re-processes what
changed since the last run:

- for each file, the modification time and size saved at indexing time are
  compared with the ones on disk;
- a new file is chunked and added, a removed file has its chunks taken out of
  the store and of BM25, and a changed file is removed and then added again;
- BM25 only stores raw counts (term frequencies and lengths), so removing a
  chunk leaves no stale value behind: IDF and the average length are
  recomputed at query time.

Other settings, a missing index or `--full` trigger a full rebuild. The
result is the same as a full rebuild (checked by
`tests/test_incremental.py`), but much faster:

| Run | Time |
|---|---|
| Full build | 7.8 s |
| Nothing changed | 0.3 s |
| 1 file changed, 1 added, 1 removed | 0.5 s |

### Caching

- **Index**: the chunks and the BM25 index are saved once under
  `data/processed/` and reloaded in about 0.2 s, instead of chunking the
  corpus again.
- **Search results**: stored in `data/processed/search_cache.json`, keyed by
  the query (extra spaces ignored) and k. The file is tied to the `build_id`
  that each index save writes in `manifest.json`, so re-indexing invalidates
  it. A cached query is answered without loading the index at all, which is
  what speeds up the cold start.
- **Answers**: stored in `data/cache/answers.json`, keyed by a hash of the
  model, the generation settings, the system prompt, the question and the
  text of every snippet. If any of them changes, the answer is generated
  again. The file is saved after each answer, so an interrupted
  `answer_dataset` resumes where it stopped.

A missing, corrupted or unwritable cache file never breaks a command: it
only means no cache. `--nocache` turns caching off.

| Run | Without cache | From cache |
|---|---|---|
| `search_dataset`, 100 docs questions | 1.2 s (1.6 s with Python start-up) | 0.0 s (0.35 s) |
| `answer`, one question | about 20 to 45 s | 0.4 s |

### Local HTTP API

`uv run python -m src serve` (or `make serve`) starts a small HTTP server on
`127.0.0.1:8000`, built on Python's standard `http.server`, so it needs no
extra dependency. Requests are validated with the same pydantic models as the
rest of the project.

| Endpoint | Parameters | Reply |
|---|---|---|
| `GET /health` | none | `{"status": "ok"}` |
| `GET /search` or `POST /search` | `query`, `k` (1 to 100, default 10) | `query`, `k`, `retrieved_sources` |
| `GET /answer` or `POST /answer` | `query`, `k` | the same, plus `answer` |

GET takes the parameters in the query string, POST in a JSON body. The index
and the model are loaded once and shared by every request. Errors come back
as JSON with a status code (400 bad JSON, 404 unknown endpoint, 413 body too
large, 422 invalid parameters, 503 no index, 500 generation failure), and no
request can stop the server. Requests are handled one at a time: on a CPU,
generating two answers at once would not be faster.

## Performance analysis

Measured on a 4-core laptop CPU, without a GPU.

| Metric | Required | Measured |
|---|---|---|
| Indexing the whole corpus | ≤ 5 min | 5–7 s |
| Searching 200 questions | ≤ 90 s | ~2 s |
| Recall@5, docs questions | ≥ 80% | 85.0% |
| Recall@5, code questions | ≥ 50% | 79.8% |

Recall@k from the moulinette with the default chunk size (2000):

| Dataset | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| Docs (100 questions) | 68.0% | 83.0% | 85.0% | 89.0% |
| Code (99 questions) | 52.5% | 73.7% | 79.8% | 87.9% |

### Effect of the chunk size

| `max_chunk_size` | Chunks | Docs @5 | Code @5 | Docs @10 | Code @10 |
|---|---|---|---|---|---|
| 500 | 43,009 | 82.0% | 82.8% | 85.0% | 92.9% |
| 1000 | 22,284 | 83.0% | 78.8% | 89.0% | 90.9% |
| 2000 | 11,044 | 85.0% | 79.8% | 89.0% | 87.9% |

Larger chunks help the docs questions: a whole Markdown section stays in one
chunk, so the answer and the words of the question are more likely to land
together. Smaller chunks help the code questions at k = 10: a single function
is easier to rank first when it is not mixed with its neighbours. 2000 was
kept because the docs threshold (80%) is the tighter one, and it gives the
most context per source to the model.

### Answer generation

Answers take about 18 to 27 seconds per question on this CPU, so a dataset of
100 questions takes 30 to 45 minutes. Almost all of that time is the model
reading the context (about 110 tokens per second), not writing the answer.
The model runs in float32 on CPU: on this machine it was about twice as fast
as bfloat16.

A smaller budget of 800 context tokens was tried. It was not faster on
average and the answers got worse (wrong hardware list, confusion about
default values), so 1,500 was kept.

## Design decisions

- **BM25 over TF-IDF**: BM25 saturates term frequency and normalizes by
  chunk length. In code, an identifier repeated 20 times in one long file
  should not beat a short function that uses it twice.
- **Structure-aware chunking with merging**: cutting at functions and
  headings keeps related lines together, and merging small pieces avoids
  thousands of tiny chunks with too few words to rank well.
- **Raw statistics in the index**: BM25 stores only term frequencies and
  lengths. IDF and the average length are computed at query time, so adding
  or removing a chunk never leaves stale values behind.
- **Atomic saves and a manifest**: each index file is written to a temporary
  file and then renamed, and `manifest.json` is written last. An interrupted
  `index` cannot leave a half-written index that loads without error; a
  version number in each file forces a rebuild after a format change.
- **Paths kept relative**: the corpus path is made relative to the working
  directory so every `file_path` starts with `data/raw/...`, as the grader
  expects.
- **Lazy loading**: the index and the model are only loaded when a command
  needs them, so argument errors are reported instantly.
- **Answers read from the corpus**: generation only needs the source
  locations, so it can run on any search results file.

## Challenges faced

- **Offsets that did not match.** Reading files in the default text mode
  turns `\r\n` into `\n`, which shifts every character index after it.
  Reading with `newline=""` and validating `text == file[start:end]` in the
  `Chunk` model fixed it.
- **Paths that never matched.** An absolute `raw_dir` produced paths the
  grader could not match, so recall dropped to zero. The indexer now makes
  the path relative to the working directory.
- **Chunks over the 2000-character limit.** A single function or section can
  be longer than the limit, and one oversized source invalidates the whole
  output. Such pieces are split at blank lines, line breaks or spaces before
  a hard cut.
- **Questions that paraphrase code.** Splitting identifiers into sub-words
  and indexing the file path let plain-language questions match code.
- **Slow generation on CPU.** The first version was too slow. Running in
  float32 instead of bfloat16, using `torch.inference_mode()` and capping the
  context at 1,500 tokens made it about twice as fast.
- **Never crashing.** The CLI is tested with empty queries, `k=0`, missing
  files, directories instead of files and malformed JSON. Every case prints
  an error message instead of a traceback.

## Resources

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009)
- Manning, Raghavan and Schütze, [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/), chapters 6 and 11
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers): text generation and chat templates
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [Pydantic](https://docs.pydantic.dev/), [Python Fire](https://github.com/google/python-fire), [uv](https://docs.astral.sh/uv/)

### How AI was used

AI was used to understand new concepts during the project: how RAG works,
how BM25 ranks documents and what its parameters do, how to read a Python
file's structure with `ast`, and how to run a language model with Hugging
Face Transformers. It was also used to understand error messages and to look
up library usage.

AI also helped write code for the unit tests. Every part was reviewed, tested and is understood by the author.