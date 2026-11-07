from typing import Any

from src.cache import JsonCache, make_key
from src.generation.context import SourceText
from src.generation.prompt import SYSTEM_PROMPT, build_messages, fit_contexts

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
ANSWER_CACHE_SCOPE = "answers"


class GenerationError(Exception):
    """Raised when the model cannot be loaded or fails to generate."""


class AnswerGenerator:
    """Generate grounded answers with a local causal language model.

    The model is loaded lazily on first use: loading takes a few seconds
    and commands that fail validation should not pay for it.

    With a cache, an answer already generated for the same question,
    snippets, prompt and settings is returned at once, without loading
    the model.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_context_tokens: int = 1500,
        max_new_tokens: int = 256,
        cache: JsonCache | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self.cache = cache
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> tuple[Any, Any]:
        """Return (tokenizer, model), loading them on first call.

        On CPU the model runs in float32: most CPUs have no fast bfloat16
        kernels, and float32 measured about twice as fast.

        Raises:
            GenerationError: If the model cannot be downloaded or loaded.
        """
        if self._tokenizer is None or self._model is None:
            try:
                import torch
                from transformers import (AutoModelForCausalLM,
                                          AutoTokenizer)
                cuda = torch.cuda.is_available()
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype="auto" if cuda else torch.float32)
                if cuda:
                    self._model.to("cuda")
            except (OSError, ValueError, ImportError) as e:
                raise GenerationError(
                    f"cannot load model {self.model_name}: {e}") from e
            self._model.eval()
        return self._tokenizer, self._model

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens of a string."""
        tokenizer, _ = self.load()
        return len(tokenizer.encode(text, add_special_tokens=False))

    def generate(self, question: str, contexts: list[SourceText]) -> str:
        """Answer a question from the retrieved snippets.

        Args:
            question: The user question.
            contexts: Retrieved snippets, best first.

        Returns:
            The generated answer, stripped.

        Raises:
            GenerationError: If the model cannot be loaded or crashes.
        """
        key = make_key(self.model_name, self.max_context_tokens,
                       self.max_new_tokens, SYSTEM_PROMPT,
                       " ".join(question.split()),
                       [context.text for context in contexts])
        if self.cache is not None:
            cached = self.cache.get(key)
            if isinstance(cached, str):
                return cached
        answer = self._generate(question, contexts)
        if self.cache is not None:
            self.cache.set(key, answer)
            # Saved after each answer: an interrupted run keeps its work.
            self.cache.save()
        return answer

    def _generate(self, question: str, contexts: list[SourceText]) -> str:
        """Run the model (no cache); see generate()."""
        import torch

        tokenizer, model = self.load()
        snippets = fit_contexts(contexts, self.count_tokens,
                                self.max_context_tokens)
        inputs = tokenizer.apply_chat_template(
            build_messages(question, snippets),
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        try:
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.1,
                )
        except RuntimeError as e:
            raise GenerationError(f"generation failed: {e}") from e
        # output holds the prompt followed by the answer: keep the answer.
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        answer: str = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return answer.strip()
