from __future__ import annotations

from typing import Iterable

import requests

from pdf_rag.config import AppConfig


class LocalEmbeddingClient:
    """Embeddings via local sentence-transformers (heavyweight; no network needed)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install -e '.[local]'`."
            ) from exc

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()


class OpenRouterEmbeddingClient:
    """Embeddings via the OpenRouter API (OpenAI-compatible /embeddings endpoint).

    Keeps the deployed image tiny — no torch/sentence-transformers required.
    """

    def __init__(self, api_key: str, model: str, batch_size: int = 64) -> None:
        self.model = model
        self.batch_size = batch_size
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            embeddings.extend(self._embed(batch))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.session.post(
            "https://openrouter.ai/api/v1/embeddings",
            json={"model": self.model, "input": texts},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return [item["embedding"] for item in payload.get("data", [])]


def build_embedding_client(config: AppConfig):
    """Return the configured embedding client.

    `EMBEDDING_PROVIDER=openrouter` (default) uses the OpenRouter API.
    `EMBEDDING_PROVIDER=local` uses local sentence-transformers.
    """
    if config.embedding_provider == "local":
        return LocalEmbeddingClient(config.local_embedding_model)

    if not config.openrouter_api_key:
        raise RuntimeError(
            "Missing OPENROUTER_API_KEY. Either set it or switch to "
            "EMBEDDING_PROVIDER=local for local embeddings."
        )
    return OpenRouterEmbeddingClient(
        api_key=config.openrouter_api_key,
        model=config.embedding_model,
    )
