"""LLM integration supporting Groq Cloud API and local Ollama with streaming & health checks."""

from __future__ import annotations

import json
import time
from typing import Dict, Iterator, List, Optional

import httpx
import ollama

from config.settings import get_env_or_secret, settings


def _build_chat_messages(
    system_prompt: str,
    user_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build OpenAI/Ollama-compatible chat messages with bounded history."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        for turn in history[-settings.max_history_turns :]:
            role = turn.get("role", "user")
            if role in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": role, "content": turn["content"]})
    messages.append({"role": "user", "content": user_prompt})
    return messages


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
        return _build_chat_messages(system_prompt, user_prompt, history)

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


class GroqLLMClient:
    """Wrapper around Groq's OpenAI-compatible Cloud API with streaming support."""

    _EXCLUDED_MODEL_KEYWORDS = ("whisper", "tts", "guard", "safeguard")

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        self.model = model or settings.groq_model
        self.temperature = settings.groq_temperature if temperature is None else temperature
        self._models_cache: List[str] = []
        self._models_cache_ts: float = 0.0

    def resolve_api_key(self) -> str:
        """Return explicit API key, settings key, or live env/Streamlit secret."""
        if self.api_key:
            return self.api_key
        if settings.groq_api_key:
            return settings.groq_api_key
        return get_env_or_secret("GROQ_API_KEY", "")

    def is_available(self) -> bool:
        """Return True when a Groq API key is configured."""
        return bool(self.resolve_api_key())

    def _headers(self) -> Dict[str, str]:
        key = self.resolve_api_key()
        if not key:
            raise LLMClientError("GROQ_API_KEY is not configured.")
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def _coerce_model(self, model: str | None) -> str:
        """Avoid forwarding local Ollama tags (e.g. llmgpu:latest) to Groq."""
        if not model:
            return self.resolve_active_model()
        if (
            model == settings.ollama_model
            or model in settings.recommended_models
            or ":latest" in model
        ):
            return self.resolve_active_model()
        return model

    def list_models(self, ttl_sec: float = 60.0) -> List[str]:
        """Return available Groq chat models, falling back to recommended defaults."""
        if not self.is_available():
            return list(settings.groq_recommended_models)
        now = time.monotonic()
        if self._models_cache and (now - self._models_cache_ts) < ttl_sec:
            return list(self._models_cache)
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/models", headers=self._headers())
                resp.raise_for_status()
                data = resp.json()
            ids = [
                str(item["id"])
                for item in data.get("data", [])
                if isinstance(item, dict)
                and item.get("id")
                and not any(kw in str(item["id"]).lower() for kw in self._EXCLUDED_MODEL_KEYWORDS)
            ]
            if ids:
                prioritized = [m for m in settings.groq_recommended_models if m in ids]
                remaining = sorted(m for m in ids if m not in prioritized)
                self._models_cache = prioritized + remaining
                self._models_cache_ts = now
                return list(self._models_cache)
        except Exception:
            pass
        return list(settings.groq_recommended_models)

    def resolve_active_model(self) -> str:
        """Return the configured Groq model."""
        return self.model or settings.groq_model

    def warm_up(self, model: str | None = None) -> bool:
        """Groq runs remotely; return readiness status without VRAM preload."""
        return self.is_available()

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        try:
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                return str(payload["error"].get("message") or resp.text)
        except Exception:
            pass
        return resp.text[:300]

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> str:
        """Call Groq chat completions endpoint and return generated text."""
        active_model = self._coerce_model(model)
        temp = self.temperature if temperature is None else temperature
        payload = {
            "model": active_model,
            "messages": _build_chat_messages(system_prompt, user_prompt, history),
            "temperature": temp,
            "max_tokens": max_tokens,
            "top_p": 0.9,
        }
        try:
            with httpx.Client(timeout=settings.groq_timeout_sec) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
            if resp.status_code >= 400:
                detail = self._extract_error_detail(resp)
                raise LLMClientError(f"Groq API error ({resp.status_code}) with '{active_model}': {detail}")
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str(choices[0].get("message", {}).get("content", "")).strip()
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Groq API request failed for '{active_model}': {exc}") from exc

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> Iterator[str]:
        """Stream generated text tokens incrementally from Groq SSE endpoint."""
        active_model = self._coerce_model(model)
        temp = self.temperature if temperature is None else temperature
        payload = {
            "model": active_model,
            "messages": _build_chat_messages(system_prompt, user_prompt, history),
            "temperature": temp,
            "max_tokens": max_tokens,
            "top_p": 0.9,
            "stream": True,
        }
        try:
            with httpx.Client(timeout=settings.groq_timeout_sec) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        detail = self._extract_error_detail(resp)
                        raise LLMClientError(
                            f"Groq streaming error ({resp.status_code}) with '{active_model}': {detail}"
                        )
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if raw_json == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw_json)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yield str(content)
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Groq streaming failed for '{active_model}': {exc}") from exc


class UnifiedLLMClient:
    """Router between Groq Cloud API and local Ollama with seamless fallback."""

    def __init__(
        self,
        provider: str | None = None,
        groq_client: GroqLLMClient | None = None,
        ollama_client: OllamaLLMClient | None = None,
    ) -> None:
        self.provider = (provider or settings.llm_provider or "auto").lower()
        self.groq = groq_client or GroqLLMClient()
        self.ollama = ollama_client or OllamaLLMClient()

    def set_provider(self, provider: str) -> None:
        normalized = (provider or "auto").strip().lower()
        if normalized in {"auto", "groq", "ollama"}:
            self.provider = normalized

    def set_groq_api_key(self, api_key: str) -> None:
        self.groq.api_key = (api_key or "").strip()
        self.groq._models_cache = []
        self.groq._models_cache_ts = 0.0

    def active_provider(self) -> str:
        if self.provider == "groq":
            return "groq"
        if self.provider == "ollama":
            return "ollama"
        return "groq" if self.groq.is_available() else "ollama"

    def _active_client(self):
        return self.groq if self.active_provider() == "groq" else self.ollama

    def is_available(self) -> bool:
        return self._active_client().is_available()

    def _ping(self) -> bool:
        if self.active_provider() == "groq":
            return self.groq.is_available()
        return self.ollama._ping()

    def list_local_models(self, ttl_sec: float = 5.0) -> List[str]:
        if self.active_provider() == "groq":
            return self.groq.list_models(ttl_sec=max(ttl_sec, 30.0))
        return self.ollama.list_local_models(ttl_sec=ttl_sec)

    def resolve_active_model(self) -> str:
        return self._active_client().resolve_active_model()

    def warm_up(self, model: str | None = None) -> bool:
        return self._active_client().warm_up(model=model)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> str:
        return self._active_client().generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 600,
    ) -> Iterator[str]:
        return self._active_client().stream_generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
