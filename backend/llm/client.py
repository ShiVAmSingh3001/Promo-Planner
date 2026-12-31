"""Single LLM gateway for the entire application (SPEC section 2).

Features:
- Pure-Python .env loader (never prints secrets)
- Disk cache keyed by SHA-256 request hash
- Exponential backoff retry on rate limits / transient errors
- Automatic fallback from MAIN model to SMALL model on Gemini errors
- Token, latency, and estimated-cost logging to JSONL
- Deterministic offline mock mode (LLM_PROVIDER=mock)
- Never sets temperature, top_p, or top_k on Gemini calls (AGENTS.md)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, List, Literal, Optional, TypeVar

from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)

DEFAULT_CACHE_DIR = Path(".llm_cache")
DEFAULT_LOG_PATH = Path("logs/llm_calls.jsonl")


def load_dotenv_file(env_path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    p = Path(env_path)
    if not p.exists():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class LLMSettings(BaseModel):
    provider: Literal["mock", "gemini"] = "mock"
    api_key: Optional[str] = None
    model_small: str = "gemini-3.1-flash-lite"
    model_main: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-001"
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    log_path: str = str(DEFAULT_LOG_PATH)
    max_retries: int = 3


def get_llm_settings(provider_override: Optional[str] = None) -> LLMSettings:
    load_dotenv_file()
    provider = (provider_override or os.environ.get("LLM_PROVIDER", "mock")).strip().lower()
    if provider not in ("mock", "gemini"):
        raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use 'mock' or 'gemini'.")
    return LLMSettings(
        provider=provider,  # type: ignore[arg-type]
        api_key=os.environ.get("GEMINI_API_KEY") or None,
        model_small=os.environ.get("GEMINI_MODEL_SMALL", "gemini-3.1-flash-lite"),
        model_main=os.environ.get("GEMINI_MODEL_MAIN", "gemini-3.5-flash-lite"),
        embed_model=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
    )


class LLMResponse(BaseModel):
    text: str
    model: str
    provider: str
    cached: bool
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LLMClient:
    """Centralized LLM & embeddings client with caching, retry, fallback, and mock mode."""

    def __init__(self, settings: Optional[LLMSettings] = None) -> None:
        self.settings = settings or get_llm_settings()
        self.cache_dir = Path(self.settings.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(self.settings.log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._genai_client = None

    def _get_genai_client(self):
        if self._genai_client is None:
            if not self.settings.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
            from google import genai
            self._genai_client = genai.Client(api_key=self.settings.api_key)
        return self._genai_client

    def _cache_path(self, payload: dict) -> Path:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _log_call(self, task: str, resp: LLMResponse, fallback_used: bool = False, error: Optional[str] = None) -> None:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "task": task,
            "provider": resp.provider,
            "model": resp.model,
            "cached": resp.cached,
            "latency_ms": round(resp.latency_ms, 2),
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "estimated_cost_usd": round(resp.estimated_cost_usd, 6),
            "fallback_used": fallback_used,
            "error": error,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def generate_text(
        self,
        prompt: str,
        task: str,
        tier: Literal["small", "main"] = "small",
        system_instruction: Optional[str] = None,
        mock_fn: Optional[Callable[[], str]] = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Generate text through the single gateway (no temperature/top_p/top_k set on Gemini)."""
        t0 = time.perf_counter()
        if self.settings.provider == "mock":
            text = mock_fn() if mock_fn is not None else "[mock response]"
            resp = LLMResponse(
                text=text,
                model="mock",
                provider="mock",
                cached=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self._log_call(task, resp)
            return resp

        primary_model = self.settings.model_main if tier == "main" else self.settings.model_small
        cache_key = {
            "provider": self.settings.provider,
            "model": primary_model,
            "task": task,
            "system": system_instruction or "",
            "prompt": prompt,
        }
        c_path = self._cache_path(cache_key)
        if use_cache and c_path.exists():
            data = json.loads(c_path.read_text(encoding="utf-8"))
            resp = LLMResponse(**data)
            resp.cached = True
            resp.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._log_call(task, resp)
            return resp

        models_to_try = [primary_model]
        if tier == "main" and self.settings.model_small != primary_model:
            models_to_try.append(self.settings.model_small)

        from google.genai import types

        last_err: Optional[Exception] = None
        for m_idx, model_name in enumerate(models_to_try):
            for attempt in range(self.settings.max_retries):
                try:
                    client = self._get_genai_client()
                    # Per AGENTS.md: NEVER set temperature, top_p, or top_k on Gemini calls.
                    cfg = (
                        types.GenerateContentConfig(system_instruction=system_instruction)
                        if system_instruction
                        else None
                    )
                    res = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=cfg,
                    )
                    usage = getattr(res, "usage_metadata", None)
                    p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                    # Rough Flash-Lite illustrative cost estimate (USD per 1M tokens)
                    est_cost = (p_tok * 0.10 + c_tok * 0.40) / 1_000_000.0
                    resp = LLMResponse(
                        text=str(res.text or ""),
                        model=model_name,
                        provider="gemini",
                        cached=False,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_cost_usd=est_cost,
                    )
                    if use_cache:
                        c_path.write_text(resp.model_dump_json(), encoding="utf-8")
                    self._log_call(task, resp, fallback_used=(m_idx > 0))
                    return resp
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    if any(k in msg for k in ("429", "rate", "quota", "unavailable", "503")) and attempt < self.settings.max_retries - 1:
                        time.sleep(min(2 ** attempt * 1.5, 8.0))
                        continue
                    break

        raise RuntimeError(f"LLM call failed for task={task!r}: {type(last_err).__name__}: {last_err}")

    def embed_texts(self, texts: List[str], output_dimensionality: int = 256) -> Optional[List[List[float]]]:
        """Return embedding vectors in Gemini mode, or None in mock mode (triggers BM25 fallback)."""
        if self.settings.provider != "gemini" or not texts:
            return None
        from google.genai import types

        cache_key = {
            "provider": "gemini",
            "model": self.settings.embed_model,
            "dim": output_dimensionality,
            "texts": texts,
        }
        c_path = self._cache_path(cache_key)
        if c_path.exists():
            return json.loads(c_path.read_text(encoding="utf-8"))["vectors"]

        client = self._get_genai_client()
        res = client.models.embed_content(
            model=self.settings.embed_model,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=output_dimensionality),
        )
        vectors = [list(e.values) for e in res.embeddings]
        c_path.write_text(json.dumps({"vectors": vectors}), encoding="utf-8")
        return vectors


def extract_json_object(text: str) -> dict:
    """Safely extract the first JSON object from an LLM text response."""
    raw = text.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM output")
    return json.loads(raw[start : end + 1])
