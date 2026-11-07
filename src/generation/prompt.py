from typing import Callable

from src.generation.context import SourceText

SYSTEM_PROMPT = (
    "You are an assistant that answers questions about the vLLM "
    "codebase. Answer using ONLY the numbered context snippets given by "
    "the user. Quote function, class, flag and endpoint names exactly as "
    "they appear in the snippets. Answer in 2 to 4 sentences. If the "
    "snippets do not contain the answer, say that the provided context "
    "does not answer the question instead of guessing."
)


def format_snippet(index: int, context: SourceText) -> str:
    """Render one context snippet with its location as a header."""
    source = context.source
    return (f"[{index}] {source.file_path} "
            f"(characters {source.first_character_index}-"
            f"{source.last_character_index})\n{context.text.strip()}\n")


def fit_contexts(
    contexts: list[SourceText],
    count_tokens: Callable[[str], int],
    budget: int,
) -> list[str]:
    """Format the best-ranked snippets that fit in a token budget.

    Snippets are kept in rank order and the first one that does not fit
    stops the list, so a weak snippet never pushes out a better one. The
    top snippet is always kept, cut to the budget if it is too long.

    Args:
        contexts: Retrieved snippets, best first.
        count_tokens: Returns the token length of a string.
        budget: Maximum number of tokens for all snippets together.

    Returns:
        The formatted snippets to put in the prompt.
    """
    snippets: list[str] = []
    used = 0
    for index, context in enumerate(contexts, start=1):
        snippet = format_snippet(index, context)
        size = count_tokens(snippet)
        if used + size > budget:
            if not snippets:
                # About 4 characters per token: cut, then re-check.
                snippet = snippet[:budget * 4]
                while snippet and count_tokens(snippet) > budget:
                    snippet = snippet[:int(len(snippet) * 0.9)]
                if snippet:
                    snippets.append(snippet)
            break
        snippets.append(snippet)
        used += size
    return snippets


def build_messages(question: str, snippets: list[str]) -> list[dict[str, str]]:
    """Build the chat messages sent to the model."""
    if snippets:
        context = "\n".join(snippets)
    else:
        context = "(no snippet was retrieved)"
    user = (f"Context snippets:\n\n{context}\n"
            f"Question: {question.strip()}\n"
            "Answer using only the snippets above.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
