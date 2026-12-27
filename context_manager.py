from collections.abc import Callable
from dataclasses import dataclass

from config import (
    CONTEXT_WINDOW,
    MAX_OUTPUT_TOKENS,
    OVERHEAD_TOKENS,
    TEMPERATURE
)



def calculate_available_tokens(
    system_tokens: int,
    diff_tokens: int,
    overhead_tokens: int,
    linked_tokens: int = 0,
    *,
    context_window: int = CONTEXT_WINDOW,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> int:

    counts = (
        system_tokens,
        diff_tokens,
        overhead_tokens,
        linked_tokens,
        context_window,
        max_output_tokens
    )

    # Validate token counts
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError(
            "Token counts must be non-negative integers."
        )

    if not 0 < max_output_tokens < context_window:
        raise ValueError(
            "Reserve a positive output budget smaller than the window."
        )

    used = (
        system_tokens
        + diff_tokens
        + overhead_tokens
        + linked_tokens
    )

    return context_window - max_output_tokens - used


def estimate_tokens(text: str) -> int:
    """
    Conservative approximation until we integrate
    Nemotron's actual tokenizer.
    """
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class ContextManager:

    system_prompt: str
    context_window: int = CONTEXT_WINDOW
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    overhead_tokens: int = 96
    count_tokens: Callable[[str], int] = estimate_tokens

    def __post_init__(self) -> None:

        if self.remaining("") <= 0:
            raise ValueError(
                "The fixed costs leave no room for a diff."
            )

    def remaining(self, user_text: str) -> int:

        return calculate_available_tokens(
            system_tokens=self.count_tokens(self.system_prompt),
            diff_tokens=self.count_tokens(user_text),
            overhead_tokens=self.overhead_tokens,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
        )

    def messages(self, user_text: str) -> list[dict[str, str]]:

        if self.remaining(user_text) < 0:
            raise ValueError(
                "Review request exceeds its input budget."
            )

        return [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": user_text
            }
        ]

    def ollama_options(self) -> dict[str, int | float]:
        return {
        "num_ctx": self.context_window,
        "num_predict": self.max_output_tokens,
        "temperature": TEMPERATURE
    }