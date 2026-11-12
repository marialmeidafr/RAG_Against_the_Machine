# Na 42 o home tem pouco espaço: se /sgoinfre existir, os caches do
# uv e do Hugging Face (modelo do LLM) vão para lá. Em outro PC nada muda.
# Para mudar o caminho: make run CACHE_DIR=/outro/caminho
ifneq ($(wildcard /sgoinfre),)
CACHE_DIR ?= /sgoinfre/$(USER)/.cache
endif
ifdef CACHE_DIR
export UV_CACHE_DIR := $(CACHE_DIR)/uv
export HF_HOME := $(CACHE_DIR)/huggingface
export UV_LINK_MODE := copy
endif

all: install

install:
	@echo "📦 Installing dependencies with uv..."
	@uv sync

DATASETS ?= docs code
K ?= 10
MAX_CHUNK_SIZE ?= 2000
SCOPE = UnansweredQuestions

run:
	@echo " 🤖 Starting RAG..."
	@uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)
	@for d in $(DATASETS); do \
		name=dataset_$${d}_public.json; \
		echo "\n🔎 Searching $$d questions..."; \
		uv run python -m src search_dataset \
			--dataset_path data/datasets/$(SCOPE)/$$name --k $(K) \
			--save_directory data/output/search_results/$(SCOPE) || exit 1; \
		echo "\n📊 Recall on $$d questions:"; \
		uv run python -m src evaluate \
			--student_search_results_path data/output/search_results/$(SCOPE)/$$name \
			--dataset_path data/datasets/AnsweredQuestions/$$name || exit 1; \
	done
	@for d in $(DATASETS); do \
		name=dataset_$${d}_public.json; \
		echo "\n💬 Answering $$d questions..."; \
		uv run python -m src answer_dataset \
			--student_search_results_path data/output/search_results/$(SCOPE)/$$name \
			--save_directory data/output/search_results_and_answer/$(SCOPE) || exit 1; \
	done

lint:
	@echo "🔍 Checking style (flake8)..."
	@uv run flake8 .
	@echo "🧪 Checking types (mypy)..."
	@uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

test:
	@echo "🧪 Running tests..."
	@uv run pytest -v

lint-strict:
	@uv run flake8 .
	@uv run mypy . --strict

debug:
	@echo "🐞 Starting debugger (PDB)..."
	@uv run python -m pdb -m src

clean:
	@echo "🧹 Cleaning Python and MyPy cache..."
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@rm -rf .mypy_cache .flake8_cache .pytest_cache
	@find . -type f -name "*.pyc" -delete

fclean: clean
	@echo "🗑️ Removing virtual environment..."
	@rm -rf .venv

re: fclean all

.PHONY: all install run debug clean fclean lint lint-strict test re