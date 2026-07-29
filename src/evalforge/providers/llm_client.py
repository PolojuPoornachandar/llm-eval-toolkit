"""Thin wrapper around an OpenAI-compatible chat completion endpoint.

Groq exposes an OpenAI-compatible API, so both providers are supported through
the same client by swapping base_url + api_key + default model.
"""
from __future__ import annotations

import os
from typing import ClassVar


class LLMClient:
    _BASE_URLS: ClassVar[dict[str, str | None]] = {
        "openai": None,  # use the openai library's default
        "groq": "https://api.groq.com/openai/v1",
    }
    _DEFAULT_MODELS: ClassVar[dict[str, str]] = {
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
    }

    def __init__(self, provider: str = "openai", model: str | None = None, api_key: str | None = None):
        self.provider = provider
        self.model = model or self._DEFAULT_MODELS.get(provider, "gpt-4o-mini")
        self.api_key = api_key or os.getenv(f"{provider.upper()}_API_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self.api_key}
            base_url = self._BASE_URLS.get(self.provider)
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content
