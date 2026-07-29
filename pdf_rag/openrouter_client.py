from __future__ import annotations

from typing import Iterable

import requests


class OpenRouterClient:
    def __init__(self, api_key: str, chat_model: str) -> None:
        self.chat_model = chat_model
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8502",
                "X-Title": "PDF RAG Free-Tier Chat",
            }
        )

    def answer_question(self, question: str, contexts: Iterable[str]) -> str:
        joined_context = "\n\n---\n\n".join(contexts)
        response = self.session.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json={
                "model": self.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a grounded PDF question-answering assistant (similar to ChatGPT / Gemini). "
                            "Carefully scan all provided context chunks for relevant details matching the user's question. "
                            "Answer directly, accurately, and clearly using ONLY the facts present in the retrieved context. "
                            "Structure your answer with clean paragraphs, bullet points, or bold headers where appropriate for maximum readability. "
                            "Do NOT use introductory phrases like 'Based on the retrieved context...', "
                            "'According to the document...', 'The document states...', or any conversational filler. "
                            "Cite relevant context inline as [Source N] when helpful. "
                            "If a specific detail is not present in the context, state clearly what is missing without guessing."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question:\n{question}\n\nRetrieved context:\n{joined_context}",
                    },
                ],
                "temperature": 0.2,
                "max_tokens": 1500,
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError("OpenRouter returned no completion choices.")
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        raise RuntimeError("OpenRouter returned an empty answer.")

