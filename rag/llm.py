"""Local open-weight LLM integration using Ollama with streaming and fast health checks."""

from __future__ import annotations

import time
from typing import Dict, Iterator, List, Optional

import ollama

from config.settings import settings


class LLMClientError(RuntimeError):
    """Raised when Ollama fails due to missing model, connection, or timeout."""


class OllamaLLMClient:
    """Wrapper around local Ollama server with fast health checks, keep-alive, and streaming."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.base_url = base_url or settings.ollama_base_url
        self.model = model or settings.ollama_model
        self.temperature = settings.ollama_temperature if temperature is None else temperature
        self.client = ollama.Client(host=self.base_url, timeout=settings.ollama_timeout_sec)
        self._health_client = ollama.Client(host=self.base_url, timeout=2.0)
        self._models_cache: List[str] = []
        self._models_cache_ts: float = 0.0

    def is_available(self) -> bool:
        """Fast 2-second check whether the Ollama daemon is reachable."""
        return len(self.list_local_models()) > 0 or self._ping()

    def _ping(self) -> bool:
        try:
            self._health_client.list()
            return True
        except Exception:
            return False

    def list_local_models(self, ttl_sec: float = 5.0) -> List[str]:
        """Return installed Ollama model tags with a short TTL cache."""
        now = time.monotonic()
        if self._models_cache and (now - self._models_cache_ts) < ttl_sec:
            return list(self._models_cache)
        try:
            resp = self._health_client.list()
            models = resp.get("models", []) if isinstance(resp, dict) else getattr(resp, "models", [])
            names: List[str] = []
            for m in models:
                name = (
                    m.get("model") or m.get("name")
                    if isinstance(m, dict)
                    else getattr(m, "model", None) or getattr(m, "name", None)
                )
                if name:
                    names.append(str(name))
            self._models_cache = names
            self._models_cache_ts = now
            return list(names)
        except Exception:
            return []

    def resolve_active_model(self) -> str:
        """Pick configured model if installed, otherwise fall back to first local chat model."""
        installed = self.list_local_models()
        if not installed:
            return self.model
        if self.model in installed:
            return self.model
        for preferred in settings.recommended_models:
            if preferred in installed:
                return preferred
        for name in installed:
            if "embed" not in name.lower():
                return name
        return installed[0]

    def warm_up(self, model: str | None = None) -> bool:
        """Preload model weights and KV cache into GPU/RAM so first query is fast."""
        active_model = model or self.resolve_active_model()
        try:
            self.client.chat(
                model=active_model,
                messages=[{"role": "user", "content": "hi"}],
                keep_alive=settings.ollama_keep_alive,
                options={"num_predict": 1, "num_ctx": settings.ollama_num_ctx},
            )
            return True
        except Exception:
            return False

    def _build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for turn in history[-settings.max_history_turns :]:
                role = turn.get("role", "user")
                if role in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": role, "content": turn["content"]})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def _build_options(self, temperature: float | None, max_tokens: int) -> Dict[str, float | int]:
        temp = self.temperature if temperature is None else temperature
        return {
            "temperature": temp,
            "num_predict": max_tokens,
            "num_ctx": settings.ollama_num_ctx,
            "repeat_penalty": 1.15,
            "top_p": 0.9,
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> str:
        """Call Ollama /api/chat and return generated assistant text."""
        active_model = model or self.resolve_active_model()
        messages = self._build_messages(system_prompt, user_prompt, history)
        try:
            response = self.client.chat(
                model=active_model,
                messages=messages,
                keep_alive=settings.ollama_keep_alive,
                options=self._build_options(temperature, max_tokens),
            )
        except Exception as exc:
            raise LLMClientError(
                f"Ollama error with model '{active_model}': {exc}"
            ) from exc
        if isinstance(response, dict):
            return str(response.get("message", {}).get("content", "")).strip()
        return str(response.message.content).strip()

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> Iterator[str]:
        """Yield generated text tokens incrementally from Ollama /api/chat."""
        active_model = model or self.resolve_active_model()
        messages = self._build_messages(system_prompt, user_prompt, history)
        try:
            stream = self.client.chat(
                model=active_model,
                messages=messages,
                stream=True,
                keep_alive=settings.ollama_keep_alive,
                options=self._build_options(temperature, max_tokens),
            )
            for chunk in stream:
                content = (
                    chunk.get("message", {}).get("content", "")
                    if isinstance(chunk, dict)
                    else getattr(getattr(chunk, "message", None), "content", "")
                )
                if content:
                    yield str(content)
        except Exception as exc:
            raise LLMClientError(
                f"Ollama streaming error with model '{active_model}': {exc}"
            ) from exc
