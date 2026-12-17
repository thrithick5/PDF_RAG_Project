from __future__ import annotations

import requests

from pdf_rag.config import AppConfig


def _extract_api_error(response: requests.Response) -> str:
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
        if not texts:
            return []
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
        if response.status_code >= 400:
            msg = _extract_api_error(response)
            if response.status_code == 402:
                raise RuntimeError(
                    f"OpenRouter embedding model '{self.model}' requires credits (HTTP 402: {msg}). "
                    "Add credits on OpenRouter, use a free embedding model like "
                    "'nvidia/nemotron-3.5-embed-1b:free', or switch EMBEDDING_PROVIDER=nvidia/local."
                )
            raise RuntimeError(
                f"OpenRouter embeddings failed for '{self.model}' (HTTP {response.status_code}): {msg}"
            )
        payload = response.json()
        items = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in items]


class NvidiaNimEmbeddingClient:
    """Embeddings via NVIDIA NIM API (integrate.api.nvidia.com/v1/embeddings)."""

    def __init__(
        self,
        api_key: str,
        model: str = "nvidia/llama-3.2-nv-embedqa-1b-v2",
        batch_size: int = 32,
        base_url: str = "https://integrate.api.nvidia.com/v1",
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            embeddings.extend(self._embed(batch, input_type="passage"))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], input_type="query")[0]

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = self.session.post(
            f"{self.base_url}/embeddings",
            json={
                "model": self.model,
                "input": texts,
                "input_type": input_type,
                "encoding_format": "float",
                "truncate": "END",
            },
            timeout=120,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"NVIDIA NIM embeddings failed for '{self.model}' "
                f"(HTTP {response.status_code}): {_extract_api_error(response)}"
            )
        payload = response.json()
        items = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in items]


def build_embedding_client(config: AppConfig):
    """Return the configured embedding client.

    `EMBEDDING_PROVIDER=openrouter` (default) uses the OpenRouter API.
    `EMBEDDING_PROVIDER=nvidia` uses NVIDIA NIM API (requires `NVIDIA_API_KEY`).
    `EMBEDDING_PROVIDER=local` uses local sentence-transformers.
    """
    if config.embedding_provider == "local":
        return LocalEmbeddingClient(config.local_embedding_model)

    if config.embedding_provider == "nvidia":
        if not config.nvidia_api_key:
            raise RuntimeError(
                "Missing NVIDIA_API_KEY for EMBEDDING_PROVIDER=nvidia."
            )
        return NvidiaNimEmbeddingClient(
            api_key=config.nvidia_api_key,
            model=config.nvidia_embedding_model,
        )

    if not config.openrouter_api_key:
        if config.nvidia_api_key:
            return NvidiaNimEmbeddingClient(
                api_key=config.nvidia_api_key,
                model=config.nvidia_embedding_model,
            )
        raise RuntimeError(
            "Missing OPENROUTER_API_KEY. Either set it or switch to "
            "EMBEDDING_PROVIDER=nvidia (with NVIDIA_API_KEY) or EMBEDDING_PROVIDER=local."
        )
    return OpenRouterEmbeddingClient(
        api_key=config.openrouter_api_key,
        model=config.embedding_model,
    )
