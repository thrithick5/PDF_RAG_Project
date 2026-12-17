from __future__ import annotations

import logging
import math

import requests

from pdf_rag.config import AppConfig

logger = logging.getLogger(__name__)

_RETRYABLE_EMBED_STATUS_CODES = {402, 404, 408, 429, 500, 502, 503, 504}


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


def _fit_embedding_dimension(vector: list[float], target_dim: int | None) -> list[float]:
    """Fit an embedding vector to `target_dim` using Matryoshka slicing + L2 normalization."""
    if not target_dim or len(vector) == target_dim:
        return vector
    if len(vector) > target_dim:
        sliced = vector[:target_dim]
    else:
        sliced = list(vector) + [0.0] * (target_dim - len(vector))
    norm = math.sqrt(sum(v * v for v in sliced))
    if norm > 0:
        return [v / norm for v in sliced]
    return sliced


class FastEmbedClient:
    """Lightweight local ONNX embeddings via fastembed (no PyTorch, no API limits)."""

    _model_cache: dict[str, object] = {}

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed. Run `pip install fastembed`."
            ) from exc

        if model_name not in self._model_cache:
            self._model_cache[model_name] = TextEmbedding(model_name=model_name)
        self.model = self._model_cache[model_name]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vec = next(iter(self.model.embed([text])))
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)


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
    """Embeddings via the OpenRouter API with automatic fallback to free models."""

    def __init__(
        self,
        api_key: str,
        model: str,
        batch_size: int = 64,
        fallback_models: list[str] | None = None,
        target_dimension: int | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self.target_dimension = target_dimension
        self.last_model_used: str | None = None
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def _candidate_models(self) -> list[str]:
        seen: set[str] = set()
        candidates: list[str] = []
        for m in [self.model, *self.fallback_models]:
            if m and m not in seen:
                seen.add(m)
                candidates.append(m)
        return candidates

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
        candidates = self._candidate_models()
        errors: list[str] = []

        for model in candidates:
            try:
                response = self.session.post(
                    "https://openrouter.ai/api/v1/embeddings",
                    json={"model": model, "input": texts},
                    timeout=120,
                )
            except requests.RequestException as exc:
                logger.warning("OpenRouter embedding request failed for %s: %s", model, exc)
                errors.append(f"{model}: {exc}")
                continue

            if response.status_code >= 400:
                msg = _extract_api_error(response)
                logger.warning("OpenRouter embeddings HTTP %s for %s: %s", response.status_code, model, msg)
                errors.append(f"{model} (HTTP {response.status_code}): {msg}")
                if response.status_code in _RETRYABLE_EMBED_STATUS_CODES:
                    continue
                raise RuntimeError(
                    f"OpenRouter embeddings failed for '{model}' (HTTP {response.status_code}): {msg}"
                )

            payload = response.json()
            items = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
            if len(items) != len(texts):
                errors.append(f"{model}: returned {len(items)} embeddings for {len(texts)} inputs")
                continue

            self.last_model_used = model
            return [
                _fit_embedding_dimension(item["embedding"], self.target_dimension)
                for item in items
            ]

        raise RuntimeError(
            "OpenRouter embeddings failed across candidate models "
            f"({'; '.join(errors)})."
        )


class NvidiaNimEmbeddingClient:
    """Embeddings via NVIDIA NIM API (integrate.api.nvidia.com/v1/embeddings)."""

    def __init__(
        self,
        api_key: str,
        model: str = "nvidia/llama-3.2-nv-embedqa-1b-v2",
        batch_size: int = 32,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        target_dimension: int | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.base_url = base_url.rstrip("/")
        self.target_dimension = target_dimension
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
        return [
            _fit_embedding_dimension(item["embedding"], self.target_dimension)
            for item in items
        ]


def build_embedding_client(config: AppConfig):
    """Return the configured embedding client.

    `EMBEDDING_PROVIDER=fastembed` (default) uses lightweight local ONNX embeddings (no API limits).
    `EMBEDDING_PROVIDER=openrouter` uses the OpenRouter API.
    `EMBEDDING_PROVIDER=nvidia` uses NVIDIA NIM API (requires `NVIDIA_API_KEY`).
    `EMBEDDING_PROVIDER=local` uses local sentence-transformers.
    """
    if config.embedding_provider == "fastembed":
        model_name = config.embedding_model or "BAAI/bge-small-en-v1.5"
        if "/" not in model_name or model_name.startswith(("nvidia/", "openai/")):
            model_name = "BAAI/bge-small-en-v1.5"
        return FastEmbedClient(model_name=model_name)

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
            target_dimension=config.embedding_dimension,
        )

    if not config.openrouter_api_key:
        if config.nvidia_api_key:
            return NvidiaNimEmbeddingClient(
                api_key=config.nvidia_api_key,
                model=config.nvidia_embedding_model,
                target_dimension=config.embedding_dimension,
            )
        raise RuntimeError(
            "Missing OPENROUTER_API_KEY. Either set it or switch to "
            "EMBEDDING_PROVIDER=nvidia (with NVIDIA_API_KEY) or EMBEDDING_PROVIDER=local."
        )
    return OpenRouterEmbeddingClient(
        api_key=config.openrouter_api_key,
        model=config.embedding_model,
        fallback_models=config.openrouter_embedding_fallbacks,
        target_dimension=config.embedding_dimension,
    )
