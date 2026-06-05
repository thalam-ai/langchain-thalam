"""ThalamEmbeddings — placeholder.

The thalam. catalog already includes embedding models (e.g. `baai/bge-m3`,
`qwen/qwen3-embedding-0.6b`), but this SDK does not wire them up yet. For now,
instantiation raises NotImplementedError; embeddings support is planned for a
future release once the OpenAI-compatible `POST /v1/embeddings` path is confirmed.

To enable it later, swap the `raise NotImplementedError` for the OpenAIEmbeddings
parent init — the rest of the wiring (env var, base URL, headers) is the same
shape as ChatThalam.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import OpenAIEmbeddings


class ThalamEmbeddings(OpenAIEmbeddings):
    """Embeddings via thalam. (not yet generally available).

    Raises NotImplementedError on instantiation. Will be wired up once
    thalam. ships the public embeddings endpoint.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401, ARG002
        raise NotImplementedError(
            "Embeddings are not wired up in langchain-thalam yet. The thalam. "
            "catalog includes embedding models (e.g. baai/bge-m3) — this class "
            "will be enabled in a future release. See https://www.thalam.ai/models."
        )
