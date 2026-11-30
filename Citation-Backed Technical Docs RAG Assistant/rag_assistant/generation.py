"""Grounded answer generation and citation enforcement."""

from __future__ import annotations

import os
import re
from collections.abc import Callable

from .retrieval import SearchResult

REFUSAL = "I don't know based on the provided documentation."
_CITATION_RE = re.compile(r"\[[^\]\n]+(?:, lines? [^\]\n]+|, page \d+)?\]")


def build_prompt(question: str, results: list[SearchResult]) -> str:
    context = "\n\n".join(
        f"SOURCE {index}: {result.chunk.citation}\n{result.chunk.text}"
        for index, result in enumerate(results, start=1)
    )
    return f"""You are a technical documentation assistant. Answer only from the context below.
If the answer is not supported by the context, say exactly: {REFUSAL}
After every factual claim, append the source tag for the supporting chunk. Never invent file names,
line numbers, page numbers, APIs, or behavior. Be concise and distinguish separate claims.

QUESTION:
{question}

CONTEXT:
{context}
"""


def _with_citations(answer: str, results: list[SearchResult]) -> str:
    citations = [result.chunk.citation for result in results]
    if not citations or _CITATION_RE.search(answer):
        return answer.strip()
    return answer.strip() + " " + citations[0]


class GroundedAnswerer:
    def __init__(self, llm: Callable[[str], str] | None = None) -> None:
        self.llm = llm

    def answer(self, question: str, results: list[SearchResult]) -> str:
        if not results:
            return REFUSAL
        if self.llm is not None:
            response = self.llm(build_prompt(question, results)).strip()
            if not response or response == REFUSAL:
                return REFUSAL
            return _with_citations(response, results)
        claims = []
        for result in results[:3]:
            excerpt = " ".join(result.chunk.text.split())
            if excerpt:
                claims.append(f"{excerpt} {result.chunk.citation}")
        return "\n\n".join(claims) if claims else REFUSAL

    @classmethod
    def from_openai(cls, model: str | None = None) -> "GroundedAnswerer":
        """Create an optional OpenAI-backed answerer; the import is deferred."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI generation requires the optional openai package") from exc
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        selected_model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

        def complete(prompt: str) -> str:
            response = client.chat.completions.create(
                model=selected_model,
                temperature=0,
                messages=[{"role": "system", "content": prompt}],
            )
            return response.choices[0].message.content or REFUSAL

        return cls(complete)
