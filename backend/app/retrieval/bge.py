"""Local dense embeddings from a pinned BGE-M3 snapshot."""

import asyncio
from importlib import import_module
from typing import Protocol, cast

MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "84790c1a606f60d06c6932e4ecdd174b466d84ac"


class _Encoded(Protocol):
    def tolist(self) -> list[list[float]]: ...


class _Encoder(Protocol):
    def encode(self, texts: list[str], *, normalize_embeddings: bool) -> _Encoded: ...


class BgeM3:
    # Include the revision so an upgrade cannot reuse vectors from an older model.
    model_id = f"{MODEL_NAME}@{MODEL_REVISION}"

    def __init__(self, device: str) -> None:
        try:
            library = import_module("sentence_transformers")
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise RuntimeError("Install the embeddings extra: uv sync --extra embeddings") from None
        self._encoder = cast(
            _Encoder,
            library.SentenceTransformer(
                MODEL_NAME,
                revision=MODEL_REVISION,
                device=device,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
            ),
        )
        self._lock = asyncio.Lock()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with self._lock:
            result = await asyncio.to_thread(self._encoder.encode, texts, normalize_embeddings=True)
        return result.tolist()
