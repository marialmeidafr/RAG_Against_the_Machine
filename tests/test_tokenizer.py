import pytest

from src.retrieval.tokenizer import tokenize


# --- identifier splitting --------------------------------------------------

def test_snake_case_keeps_full_and_parts() -> None:
    tokens = tokenize("get_model_config")
    assert "get_model_config" in tokens
    assert {"get", "model", "config"} <= set(tokens)


def test_camel_case() -> None:
    tokens = tokenize("ModelConfig")
    assert "modelconfig" in tokens
    assert {"model", "config"} <= set(tokens)


def test_acronym_followed_by_word() -> None:
    tokens = tokenize("HTTPServer")
    assert {"http", "server"} <= set(tokens)
    assert "h" not in tokens


def test_leading_underscores_still_give_the_name() -> None:
    # "__init__" has a single part, but "init" must still be searchable
    assert "init" in tokenize("__init__")
    assert "private" in tokenize("_private")


def test_lowercase_output() -> None:
    assert all(t == t.lower() for t in tokenize("LoRA vLLM KVCache"))


# --- filtering -------------------------------------------------------------

def test_question_drops_stopwords() -> None:
    tokens = tokenize("How does vLLM handle LoRA?")
    assert "how" not in tokens
    assert "does" not in tokens
    assert {"vllm", "lora", "handle"} <= set(tokens)


def test_single_characters_are_dropped() -> None:
    assert tokenize("a b c") == []
    assert "v" not in tokenize("vLLM")


@pytest.mark.parametrize("text", ["", "   ", "?!.,;:()[]{}", "\n\t"])
def test_no_words_gives_empty_list(text: str) -> None:
    assert tokenize(text) == []


def test_lone_underscores_are_not_tokens() -> None:
    assert tokenize("_ __ ___") == []


# --- properties the BM25 relies on -----------------------------------------

def test_term_frequency_is_kept() -> None:
    # a list, not a set: BM25 needs to count repetitions
    assert tokenize("cache cache cache").count("cache") == 3


def test_deterministic() -> None:
    text = "class LLMEngine:\n    def add_request(self, prompt): ..."
    assert tokenize(text) == tokenize(text)


def test_numbers() -> None:
    tokens = tokenize("max_model_len 4096 fp16")
    assert "4096" in tokens
    assert "fp16" in tokens
