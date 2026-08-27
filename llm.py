"""
Groq LLM Integration Module
Wraps the Groq API via LangChain's ChatGroq.
"""

import os
from typing import Optional

from langchain_groq import ChatGroq
from rich.console import Console

console = Console()

# All currently available Groq models (as of mid-2025).
# Pass any of these as `model_name` to get_llm().
GROQ_MODELS = {
    # ── Llama 3.x ──────────────────────────────────────────────────────────
    "llama-3.3-70b-versatile":   "Meta Llama 3.3 70B — best quality",
    "llama-3.1-8b-instant":      "Meta Llama 3.1 8B  — fastest / lowest latency",
    "llama3-70b-8192":           "Meta Llama 3 70B   — 8 k ctx",
    "llama3-8b-8192":            "Meta Llama 3 8B    — 8 k ctx",
    # ── Mixtral ────────────────────────────────────────────────────────────
    "mixtral-8x7b-32768":        "Mixtral 8x7B — 32 k ctx, great for long docs",
    # ── Gemma ──────────────────────────────────────────────────────────────
    "gemma2-9b-it":              "Google Gemma 2 9B",
    "gemma-7b-it":               "Google Gemma 7B",
}

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_llm(
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    api_key: Optional[str] = None,
) -> ChatGroq:
    """
    Create and return a ChatGroq LLM instance.

    Args:
        model_name:  Groq model ID (see GROQ_MODELS dict for options).
        temperature: Sampling temperature — lower = more deterministic.
        max_tokens:  Maximum tokens in the response.
        api_key:     Groq API key. Falls back to the GROQ_API_KEY env variable.

    Returns:
        LangChain ChatGroq instance.

    Raises:
        ValueError: If no API key is found.
    """
    resolved_key = api_key or os.getenv("GROQ_API_KEY")
    if not resolved_key:
        raise ValueError(
            "Groq API key not found. "
            "Set the GROQ_API_KEY environment variable or pass api_key=<key>."
        )

    if model_name not in GROQ_MODELS:
        console.print(
            f"[yellow]Warning:[/yellow] '{model_name}' is not in the known model list. "
            "Proceeding anyway — check https://console.groq.com/docs/models for valid IDs."
        )

    console.print(
        f"[cyan]LLM:[/cyan] [bold]{model_name}[/bold]  "
        f"[dim]temperature={temperature}  max_tokens={max_tokens}[/dim]"
    )

    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        groq_api_key=resolved_key,
    )
    return llm


def list_models() -> None:
    """Print all available Groq models to the console."""
    console.print("\n[bold underline]Available Groq Models[/bold underline]")
    for model_id, description in GROQ_MODELS.items():
        console.print(f"  [green]{model_id:<35}[/green] {description}")
    console.print()
