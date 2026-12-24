"""Unified cloud & local edge LLM client for CDP-C2 (DeepSeek API + Ollama).

Supports:
1. OpenAI-compatible HTTP endpoints (e.g., DeepSeek cloud API ``deepseek-chat``).
2. Local air-gapped Ollama endpoints (``http://127.0.0.1:11434/api/chat``) with
   explicit ``think: false`` control for Qwen3 models, deterministic JSON mode,
   and automatic SHA-256 weight-digest provenance logging.
3. Non-blocking single-worker timeout rotation so stalled calls never contaminate
   subsequent cycles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import json
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from command_agent.llm_config import resolve


@dataclass(frozen=True)
class LLMCallResult:
    """Standardized response + full provenance telemetry for one System-2 query."""

    ok: bool
    status: str  # "ok" | "timeout" | "json_error" | "api_error"
    parsed_json: dict[str, Any] | None
    raw_text: str
    latency_ms: float
    provider: str
    model_requested: str
    model_resolved: str | None
    model_digest: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None = None


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse the first top-level JSON object from model output."""
    cleaned = text.strip()
    # Strip optional <think>...</think> blocks if a reasoning model emits them
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", cleaned).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("LLM_OUTPUT_NO_JSON_START")
    depth = 0
    in_string = False
    escaped = False
    end = -1
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end < 0:
        raise ValueError("LLM_OUTPUT_UNBALANCED_JSON")
    snippet = cleaned[start:end]
    try:
        obj = json.loads(snippet)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
        try:
            obj = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM_OUTPUT_INVALID_JSON:{exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("LLM_OUTPUT_NOT_JSON_OBJECT")
    return obj


def _open_url(req: urllib.request.Request, timeout: float):
    host = (req.host or "").split(":")[0].lower()
    if host in {"127.0.0.1", "localhost"} or host.endswith((".aliyuncs.com", ".cn", ".volces.com")):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def query_ollama_digests(base_url: str = "http://127.0.0.1:11434", timeout: float = 5.0) -> dict[str, str]:
    """Return mapping of local Ollama model name -> full SHA-256 weight digest."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        result: dict[str, str] = {}
        for item in payload.get("models") or []:
            name = str(item.get("name") or "")
            digest = str(item.get("digest") or "")
            if name and digest:
                result[name] = digest
        return result
    except Exception:  # noqa: BLE001
        return {}


class UnifiedJSONLLMClient:
    """Thread-safe JSON-mode client supporting both DeepSeek cloud and local Ollama."""

    def __init__(
        self,
        *,
        provider: str = "deepseek",  # "deepseek" | "ollama"
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 320,
        socket_timeout_s: float = 35.0,
        ollama_think: bool = False,
        retries: int = 1,
        config_path: str | None = None,
    ):
        self.provider = provider.strip().lower()
        if self.provider not in {"deepseek", "ollama"}:
            raise ValueError(f"UNSUPPORTED_LLM_PROVIDER:{provider}")

        if self.provider == "deepseek":
            self.api_key = resolve("deepseek", "api_key", api_key, "DEEPSEEK_API_KEY", "", config_path)
            self.base_url = resolve(
                "deepseek", "base_url", base_url, "DEEPSEEK_BASE_URL",
                "https://api.deepseek.com", config_path,
            ).rstrip("/")
            if self.base_url.endswith("/chat/completions"):
                self.base_url = self.base_url[: -len("/chat/completions")].rstrip("/")
            self.model = resolve(
                "deepseek", "model", model, "DEEPSEEK_MODEL", "deepseek-chat", config_path,
            )
            self.model_digest: str | None = None
        else:
            self.api_key = ""
            self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
            self.model = model or "qwen3:8b"
            digests = query_ollama_digests(self.base_url)
            self.model_digest = digests.get(self.model)

        self.temperature = float(temperature)
        self.max_tokens = max(64, int(max_tokens))
        self.socket_timeout_s = max(2.0, float(socket_timeout_s))
        self.ollama_think = bool(ollama_think)
        self.retries = max(0, int(retries))

        self.last_model_resolved: str | None = self.model if self.provider == "ollama" else None
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"llm-{self.provider}")

    @property
    def available(self) -> bool:
        if self.provider == "deepseek":
            return bool(self.api_key)
        digests = query_ollama_digests(self.base_url)
        return self.model in digests or any(k.startswith(self.model) for k in digests)

    def close(self) -> None:
        with self._lock:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _rotate_pool(self) -> None:
        with self._lock:
            old = self._pool
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"llm-{self.provider}")
        old.shutdown(wait=False, cancel_futures=True)

    def _http_call(
        self,
        system_prompt: str,
        user_prompt: str,
        sock_timeout_s: float | None = None,
    ) -> tuple[str, str | None, int | None, int | None]:
        eff_to = sock_timeout_s if sock_timeout_s is not None else self.socket_timeout_s
        if self.provider == "deepseek":
            if not self.api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set")
            body: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": False,
            }
            if ".aliyuncs.com" in self.base_url and not self.ollama_think:
                body["enable_thinking"] = False
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "command-agent/1.0",
                },
                method="POST",
            )
            with _open_url(req, timeout=eff_to) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            resolved = raw.get("model") if isinstance(raw.get("model"), str) else None
            usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
            content = str(raw["choices"][0]["message"]["content"])
            return (
                content,
                resolved,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
            )

        # Local Ollama native /api/chat endpoint with explicit think toggle & bounded ctx
        sys_msg = system_prompt if "/no_think" in system_prompt or self.ollama_think else f"{system_prompt}\n/no_think"
        usr_msg = user_prompt if "/no_think" in user_prompt or self.ollama_think else f"{user_prompt}\n/no_think"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": usr_msg},
            ],
            "stream": False,
            "think": self.ollama_think,
            "keep_alive": "30m",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": 2048,
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _open_url(req, timeout=eff_to) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        resolved = raw.get("model") if isinstance(raw.get("model"), str) else self.model
        content = str((raw.get("message") or {}).get("content") or "")
        return (
            content,
            resolved,
            raw.get("prompt_eval_count"),
            raw.get("eval_count"),
        )

    def warmup(self, timeout_s: float = 180.0) -> float:
        """Pre-load local Ollama weights into VRAM/RAM before timed benchmark loops."""
        if self.provider != "ollama":
            return 0.0
        t0 = time.perf_counter()
        old_to = self.socket_timeout_s
        try:
            self.socket_timeout_s = max(old_to, timeout_s)
            self._http_call("Return JSON only. /no_think", 'Output {"ready": true} /no_think')
        finally:
            self.socket_timeout_s = old_to
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def _call_with_retries(
        self,
        system_prompt: str,
        user_prompt: str,
        sock_timeout_s: float | None = None,
    ) -> tuple[dict[str, Any], str, str | None, int | None, int | None]:
        last_err: Exception | None = None
        last_raw = ""
        resolved: str | None = None
        p_tok: int | None = None
        c_tok: int | None = None
        for attempt in range(self.retries + 1):
            try:
                prompt = user_prompt
                if attempt > 0:
                    prompt = (
                        user_prompt
                        + "\n\nIMPORTANT: Return ONLY one valid JSON object matching the schema."
                    )
                last_raw, resolved, p_tok, c_tok = self._http_call(
                    system_prompt, prompt, sock_timeout_s=sock_timeout_s,
                )
                parsed = extract_json_object(last_raw)
                return parsed, last_raw, resolved, p_tok, c_tok
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.retries:
                    break
        assert last_err is not None
        if isinstance(last_err, ValueError) and str(last_err).startswith("LLM_OUTPUT_"):
            raise last_err
        raise RuntimeError(str(last_err)) from last_err

    def query_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget_ms: float | None = None,
    ) -> LLMCallResult:
        """Execute a JSON query with optional non-blocking deadline truncation."""
        t0 = time.perf_counter()
        with self._lock:
            pool = self._pool
        timeout_s = None if budget_ms is None else max(0.05, float(budget_ms) / 1000.0)
        sock_to = (
            self.socket_timeout_s
            if timeout_s is None
            else min(self.socket_timeout_s, timeout_s + 0.15)
        )
        fut = pool.submit(self._call_with_retries, system_prompt, user_prompt, sock_to)
        try:
            parsed, raw_text, resolved, p_tok, c_tok = fut.result(timeout=timeout_s)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resolved:
                self.last_model_resolved = resolved
            return LLMCallResult(
                ok=True,
                status="ok",
                parsed_json=parsed,
                raw_text=raw_text,
                latency_ms=dt_ms,
                provider=self.provider,
                model_requested=self.model,
                model_resolved=self.last_model_resolved,
                model_digest=self.model_digest,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
        except FutureTimeoutError:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._rotate_pool()
            return LLMCallResult(
                ok=False,
                status="timeout",
                parsed_json=None,
                raw_text="",
                latency_ms=dt_ms,
                provider=self.provider,
                model_requested=self.model,
                model_resolved=self.last_model_resolved,
                model_digest=self.model_digest,
                prompt_tokens=None,
                completion_tokens=None,
                error=f"exceeded_budget_ms:{budget_ms}",
            )
        except ValueError as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return LLMCallResult(
                ok=False,
                status="json_error",
                parsed_json=None,
                raw_text="",
                latency_ms=dt_ms,
                provider=self.provider,
                model_requested=self.model,
                model_resolved=self.last_model_resolved,
                model_digest=self.model_digest,
                prompt_tokens=None,
                completion_tokens=None,
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            is_to = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            return LLMCallResult(
                ok=False,
                status="timeout" if is_to else "api_error",
                parsed_json=None,
                raw_text="",
                latency_ms=dt_ms,
                provider=self.provider,
                model_requested=self.model,
                model_resolved=self.last_model_resolved,
                model_digest=self.model_digest,
                prompt_tokens=None,
                completion_tokens=None,
                error=str(exc),
            )
