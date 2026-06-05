"""ChatThalam — LangChain chat model for the thalam. API.

Wraps `langchain_openai.ChatOpenAI` and configures it to talk to
`https://api.thalam.ai/v1`. Every feature of ChatOpenAI works unchanged:
streaming, tool calls, structured output, async, batching.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from langchain_openai import ChatOpenAI
from pydantic import model_validator

THALAM_DEFAULT_BASE_URL = "https://api.thalam.ai/v1"
THALAM_API_KEY_ENV = "THALAM_API_KEY"
PROVIDER_HEADER = {"X-Thalam-Provider-SDK": "langchain-thalam"}


class ChatThalam(ChatOpenAI):
    """thalam. chat model.

    Routes to any text model available on the thalam. catalog. Use any
    valid `model_id` from `GET /v1/models`. Common picks:

    - `deepseek/deepseek-v4-pro`     — flagship reasoning, 1M ctx
    - `deepseek/deepseek-v3.2`       — strong general intelligence, fast
    - `deepseek/deepseek-v4-flash`   — fast, low-cost
    - `qwen/qwen3-max`               — frontier multilingual + Arabic
    - `moonshotai/kimi-k2-thinking`  — long-context reasoning
    - `zhipu/glm-5.1`                — multimodal-capable
    - `anthropic/claude-opus-4.8`    — flagship reasoning (via gateway)
    - `anthropic/claude-opus-4.7`    — premium reasoning (via gateway)
    - `openai/gpt-5.4`               — OpenAI flagship (via gateway)
    - `meta-llama/llama-3.3-70b-instruct`

    Example:

        from langchain_thalam import ChatThalam

        llm = ChatThalam(model="deepseek/deepseek-v3.2", temperature=0)
        # API key auto-read from THALAM_API_KEY

        result = llm.invoke("Reply with the single word: OK")
        print(result.content)
    """

    @model_validator(mode="before")
    @classmethod
    def _wire_thalam_defaults(cls, values: Any) -> Any:
        """Inject thalam-specific defaults BEFORE ChatOpenAI's own validator runs.

        We translate thalam-only env / defaults into the OpenAI-compatible
        kwargs that ChatOpenAI's parent validator expects (api_key, base_url,
        default_headers).
        """
        if not isinstance(values, dict):
            return values

        # API key: prefer explicit, then THALAM_API_KEY env var.
        # We must populate one of the names ChatOpenAI checks, otherwise the
        # underlying openai.AsyncOpenAI constructor errors before our other
        # config can take effect.
        has_explicit_key = any(
            k in values and values[k]
            for k in ("api_key", "openai_api_key")
        )
        if not has_explicit_key:
            env_key = os.environ.get(THALAM_API_KEY_ENV)
            if env_key:
                values["api_key"] = env_key
            else:
                raise ValueError(
                    f"thalam. API key not provided. Pass `api_key=...` or set "
                    f"the {THALAM_API_KEY_ENV} environment variable. "
                    f"Get a key at https://www.thalam.ai (sign up, no card)."
                )

        # Base URL — default to thalam's, allow override.
        has_explicit_url = any(
            k in values and values[k]
            for k in ("base_url", "openai_api_base")
        )
        if not has_explicit_url:
            values["base_url"] = THALAM_DEFAULT_BASE_URL

        # Identifying header (additive — don't clobber user-passed headers)
        headers = dict(values.get("default_headers") or {})
        for k, v in PROVIDER_HEADER.items():
            headers.setdefault(k, v)
        values["default_headers"] = headers

        return values

    @property
    def _llm_type(self) -> str:
        return "chat-thalam"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        # LangChain serialises these for tracing — surface the provider
        params = super()._identifying_params
        params["provider"] = "thalam."
        return params
