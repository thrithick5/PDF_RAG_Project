from __future__ import annotations

import logging
import re
from typing import Any, Iterable

import requests

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an accurate, grounded PDF question-answering assistant. "
    "Carefully examine every provided context chunk before answering. "
    "Synthesize facts across all relevant chunks and answer directly, clearly, and thoroughly "
    "using ONLY information present in the retrieved context. "
    "Preserve exact numbers, dates, names, clauses, identifiers, and technical terms verbatim. "
    "Use clean formatting (short paragraphs, bullet points, or bold section labels) when it improves clarity. "
    "Cite supporting chunks inline as [Source N]. "
    "Do NOT begin with filler phrases like 'Based on the retrieved context...', "
    "'According to the document...', or 'The provided text states...'. "
    "If the retrieved context does not contain enough information to answer any part of the question, "
    "explicitly state what is missing without guessing or fabricating details."
)

_RETRYABLE_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}


def is_safety_checker_output(text: str) -> bool:
    """Return True if a router/model returned a guardrail classification instead of an answer."""
    lowered = text.strip().lower()
    if not lowered:
        return False
    if "user safety" in lowered or "safety categories" in lowered:
        return True
    if re.fullmatch(r"user\s*safety\s*:\s*safe", lowered):
        return True
    return False


def _build_messages(
    question: str,
    contexts: Iterable[str],
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    joined_context = "\n\n---\n\n".join(contexts)
    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]

    if history:
        # Include up to the last 4 turns (8 messages) for conversational continuity without overflowing context.
        for item in history[-8:]:
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:2000]})

    messages.append(
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nRetrieved context:\n{joined_context}",
        }
    )
    return messages


def _extract_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if payload.get("detail"):
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text[:300].strip() or f"HTTP {response.status_code}"


class OpenRouterClient:
    """Chat client for OpenRouter with automatic model-level fallback."""

    def __init__(
        self,
        api_key: str,
        chat_model: str,
        fallback_models: list[str] | None = None,
        referer: str = "https://pdf-rag-project.onrender.com",
    ) -> None:
        self.chat_model = chat_model
        self.fallback_models = [m for m in (fallback_models or []) if m and m != chat_model]
        self.last_model_used: str | None = None
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": referer,
                "X-Title": "PDF RAG Chat",
            }
        )

    def _candidate_models(self) -> list[str]:
        seen: set[str] = set()
        candidates: list[str] = []
        for model in [self.chat_model, *self.fallback_models]:
            if model and model not in seen:
                seen.add(model)
                candidates.append(model)
        return candidates

    def answer_question(
        self,
        question: str,
        contexts: Iterable[str],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context_list = list(contexts)
        messages = _build_messages(question, context_list, history=history)
        candidates = self._candidate_models()
        errors: list[str] = []

        for model in candidates:
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.15,
                "max_tokens": 2048,
            }
            try:
                response = self.session.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    json=body,
                    timeout=120,
                )
            except requests.RequestException as exc:
                logger.warning("OpenRouter request failed for model %s: %s", model, exc)
                errors.append(f"{model}: {exc}")
                continue

            if response.status_code >= 400:
                msg = _extract_error_message(response)
                logger.warning("OpenRouter HTTP %s for %s: %s", response.status_code, model, msg)
                errors.append(f"{model} (HTTP {response.status_code}): {msg}")
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    continue
                if response.status_code in {400, 402, 403}:
                    # Non-retryable client/billing errors for a specific model (or key): still try next free model on 400/403
                    if response.status_code == 400 and len(candidates) > 1:
                        continue
                response.raise_for_status()

            payload = response.json()
            choices = payload.get("choices", [])
            if not choices:
                errors.append(f"{model}: no completion choices returned")
                continue

            message = choices[0].get("message", {})
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                errors.append(f"{model}: returned empty content")
                continue

            if is_safety_checker_output(content):
                logger.warning("Model %s returned safety-checker output; trying fallback.", model)
                errors.append(f"{model}: returned safety-checker output ({content.strip()!r})")
                continue

            self.last_model_used = str(payload.get("model") or model)
            return content.strip()

        detail = "; ".join(errors) if errors else "No completion returned."
        raise RuntimeError(f"OpenRouter failed across candidate models ({detail}).")


class NvidiaNimClient:
    """Direct chat client for NVIDIA NIM free developer API (integrate.api.nvidia.com)."""

    def __init__(
        self,
        api_key: str,
        chat_model: str = "nvidia/nemotron-3-ultra-550b-a55b",
        base_url: str = "https://integrate.api.nvidia.com/v1",
    ) -> None:
        self.chat_model = chat_model
        self.base_url = base_url.rstrip("/")
        self.last_model_used: str | None = None
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def answer_question(
        self,
        question: str,
        contexts: Iterable[str],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        messages = _build_messages(question, list(contexts), history=history)
        response = self.session.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.chat_model,
                "messages": messages,
                "temperature": 0.15,
                "max_tokens": 2048,
                "stream": False,
            },
            timeout=120,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"NVIDIA NIM HTTP {response.status_code} for {self.chat_model}: "
                f"{_extract_error_message(response)}"
            )
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError("NVIDIA NIM returned no completion choices.")
        content = choices[0].get("message", {}).get("content")
        if isinstance(content, str) and content.strip():
            self.last_model_used = str(payload.get("model") or self.chat_model)
            return content.strip()
        raise RuntimeError("NVIDIA NIM returned an empty answer.")


class FallbackChatClient:
    """Try primary chat client and fall back to secondary provider on failure."""

    def __init__(self, clients: list[Any]) -> None:
        self.clients = clients
        self.last_model_used: str | None = None

    @property
    def chat_model(self) -> str:
        return getattr(self.clients[0], "chat_model", "unknown") if self.clients else "unknown"

    def answer_question(
        self,
        question: str,
        contexts: Iterable[str],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context_list = list(contexts)
        errors: list[str] = []
        for client in self.clients:
            try:
                answer = client.answer_question(question, context_list, history=history)
                self.last_model_used = getattr(client, "last_model_used", None) or getattr(
                    client, "chat_model", None
                )
                return answer
            except Exception as exc:
                logger.warning("Chat client %s failed: %s", type(client).__name__, exc)
                errors.append(str(exc))
        raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))
