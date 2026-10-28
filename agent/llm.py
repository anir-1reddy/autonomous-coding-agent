"""Provider-agnostic chat client built on the `openai` library.

Works with any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, NVIDIA NIM,
local Ollama) because they all speak the same HTTP format.

What this layer adds on top of the raw SDK:
  * retry with exponential backoff on HTTP 429 / 5xx / network errors
  * automatic model fallback: a 404 (retired model) or repeated 5xx (overloaded
    model) moves to the next model in the configured list, for the rest of the run
  * a minimum delay between calls (gentle on free tiers)
  * token accounting across the whole run
  * secret scrubbing in every error message
  * tool-call normalisation so the rest of the code never touches SDK objects
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import openai
from openai import OpenAI

from agent.config import LLMConfig

# Status codes that are worth retrying. 4xx other than 429 are our mistake
# (bad model name, bad request), so retrying would only waste quota.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

# Status codes that mean "this particular model is the problem", not the request
# and not a temporary rate limit. After these, switch to the next model.
MODEL_FAILURE_STATUS = {404, 410, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """A chat request failed after all retries, or failed permanently."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Usage:
    """Token counts reported by the provider for one call or a whole run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_api(cls, raw: Any) -> "Usage":
        """Build from the SDK usage object; missing fields become 0."""
        if raw is None:
            return cls()
        prompt = int(getattr(raw, "prompt_tokens", 0) or 0)
        completion = int(getattr(raw, "completion_tokens", 0) or 0)
        total = int(getattr(raw, "total_tokens", 0) or 0) or (prompt + completion)
        return cls(prompt, completion, total)


@dataclass
class ToolCall:
    """One tool call requested by the model, normalised."""

    id: str
    name: str
    arguments: str = "{}"

    def parsed_arguments(self) -> dict[str, Any]:
        """Arguments as a dict. Raises ValueError if the model sent bad JSON."""
        try:
            data = json.loads(self.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Arguments for tool {self.name!r} are not valid JSON: {self.arguments!r}"
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(f"Arguments for tool {self.name!r} must be a JSON object.")
        return data


@dataclass
class LLMReply:
    """Everything one model turn gives us."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    model: str = ""

    def as_assistant_message(self) -> dict[str, Any]:
        """The dict to append to the chat history for this turn."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class LLMClient:
    """Thin, predictable wrapper around `client.chat.completions.create`."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._sleep = sleep
        self._clock = clock
        self._last_call_at: float | None = None
        self._client = client or OpenAI(
            api_key=config.api_key(),
            base_url=config.base_url,
            timeout=config.request_timeout,
            # We do our own retries so behaviour is the same for every provider.
            max_retries=0,
        )
        # Index into config.models. Advances when a model is retired/overloaded.
        self.model_index = 0
        self.model_switches: list[dict[str, Any]] = []
        self.total_usage = Usage()
        self.call_count = 0

    @property
    def model(self) -> str:
        """The model currently in use (the first entry unless we switched)."""
        models = self.config.models
        if not models:
            return ""
        return models[min(self.model_index, len(models) - 1)]

    # -- public API ---------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMReply:
        """Send the conversation and return one normalised reply.

        `tools` uses the OpenAI function-calling schema. When it is None we send
        a plain chat request (text mode).
        """
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if self.config.max_tokens is not None:
            kwargs["max_tokens"] = self.config.max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        completion = self._create_with_retries(**kwargs)
        reply = self._parse(completion)
        if not reply.model:
            reply.model = self.model  # some providers omit the field
        self.call_count += 1
        self.total_usage.add(reply.usage)
        return reply

    def reset_usage(self) -> None:
        """Start counting tokens from zero (called once per agent run)."""
        self.total_usage = Usage()
        self.call_count = 0

    # -- internals ----------------------------------------------------------

    def _create_with_retries(self, **kwargs: Any) -> Any:
        """Use the current model, falling back to the next one when it fails.

        Retries within one model happen in `_request_with_retries`. If that model
        is retired (404) or still overloaded after all retries (5xx), we move on.
        Rate limits (429) never trigger a switch: they affect every model.
        """
        tried: list[str] = []
        while True:
            model = self.model
            tried.append(model)
            kwargs["model"] = model
            try:
                return self._request_with_retries(**kwargs)
            except LLMError as exc:
                can_switch = (
                    exc.status_code in MODEL_FAILURE_STATUS
                    and self.model_index + 1 < len(self.config.models)
                )
                if not can_switch:
                    if len(tried) > 1:
                        raise LLMError(
                            f"{exc} (models tried: {', '.join(tried)})",
                            status_code=exc.status_code,
                        ) from exc
                    raise
                self._switch_model(exc)

    def _switch_model(self, exc: LLMError) -> None:
        """Advance to the next model in the list and record why."""
        old = self.model
        self.model_index += 1
        new = self.model
        reason = str(exc)[:300]
        self.model_switches.append(
            {"from": old, "to": new, "status": exc.status_code, "reason": reason}
        )
        print(
            f"[llm] model {old} unavailable (HTTP {exc.status_code}); "
            f"falling back to {new}",
            file=sys.stderr,
        )

    def _request_with_retries(self, **kwargs: Any) -> Any:
        """Call the API for ONE model, retrying transient failures."""
        cfg = self.config
        last_error: Exception | None = None

        for attempt in range(cfg.max_retries + 1):
            self._throttle()
            try:
                completion = self._client.chat.completions.create(**kwargs)
                self._last_call_at = self._clock()
                return completion
            except openai.APIStatusError as exc:
                self._last_call_at = self._clock()
                status = int(getattr(exc, "status_code", 0) or 0)
                last_error = exc
                if status not in RETRYABLE_STATUS or attempt >= cfg.max_retries:
                    raise LLMError(
                        f"LLM request failed (HTTP {status}): "
                        f"{self._response_detail(exc)}",
                        status_code=status,
                    ) from exc
                delay = self._retry_delay(attempt, exc)
            except (openai.APIConnectionError, openai.APITimeoutError) as exc:
                self._last_call_at = self._clock()
                last_error = exc
                if attempt >= cfg.max_retries:
                    raise LLMError(
                        f"Could not reach the LLM endpoint after "
                        f"{cfg.max_retries + 1} attempts: {self._scrub(str(exc))}"
                    ) from exc
                delay = self._retry_delay(attempt, exc)
            except openai.OpenAIError as exc:
                # Configuration problems: retrying cannot help.
                raise LLMError(f"LLM client error: {self._scrub(str(exc))}") from exc

            print(
                f"[llm] retry {attempt + 1}/{cfg.max_retries} in {delay:.1f}s "
                f"({type(last_error).__name__})",
                file=sys.stderr,
            )
            self._sleep(delay)

        # Only reachable if max_retries was 0 and the loop body never raised.
        raise LLMError(f"LLM request failed: {last_error}")

    def _throttle(self) -> None:
        """Space out calls so free tiers do not return 429 immediately."""
        interval = self.config.min_call_interval
        if interval <= 0 or self._last_call_at is None:
            return
        remaining = interval - (self._clock() - self._last_call_at)
        if remaining > 0:
            self._sleep(remaining)

    def _retry_delay(self, attempt: int, exc: Exception) -> float:
        """Honour Retry-After when present, else use 2^attempt backoff."""
        cfg = self.config
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw:
                try:
                    return max(0.0, min(float(raw), cfg.retry_max_delay))
                except (TypeError, ValueError):
                    pass  # Retry-After can be an HTTP date; ignore those
        return min(cfg.retry_max_delay, cfg.retry_base_delay * (2**attempt))

    def _response_detail(self, exc: Exception) -> str:
        """Short, readable reason from the provider (e.g. 'model overloaded')."""
        body = getattr(getattr(exc, "response", None), "text", "") or ""
        detail = " ".join(body.split())  # collapse JSON whitespace
        if not detail:
            detail = str(exc)
        if len(detail) > 300:
            detail = detail[:300] + "..."
        return self._scrub(detail)

    def _scrub(self, text: str) -> str:
        """Remove the API key from any text we are about to show or log."""
        key = os.environ.get(self.config.api_key_env, "").strip()
        if key and len(key) >= 8:
            text = text.replace(key, "***REDACTED***")
        return text

    @staticmethod
    def _parse(completion: Any) -> LLMReply:
        """Turn the SDK response into our own small objects."""
        if not getattr(completion, "choices", None):
            raise LLMError("The provider returned no choices.")
        choice = completion.choices[0]
        message = choice.message
        calls: list[ToolCall] = []
        for raw_call in getattr(message, "tool_calls", None) or []:
            function = getattr(raw_call, "function", None)
            if function is None:  # pragma: no cover - defensive
                continue
            calls.append(
                ToolCall(
                    id=getattr(raw_call, "id", "") or "",
                    name=getattr(function, "name", "") or "",
                    arguments=getattr(function, "arguments", "") or "{}",
                )
            )
        return LLMReply(
            content=getattr(message, "content", None),
            tool_calls=calls,
            usage=Usage.from_api(getattr(completion, "usage", None)),
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(completion, "model", "") or "",
        )


# ---------------------------------------------------------------------------
# Manual smoke test:  python -m agent.llm "your prompt"
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from agent.config import load_config

    prompt = " ".join(sys.argv[1:]) or "Reply with exactly: PHASE1 OK"

    cfg = load_config()
    print(f"profile={cfg.profile} model={cfg.llm.model} base_url={cfg.llm.base_url}")
    print(f"fallback chain: {' -> '.join(cfg.llm.models)}")
    llm = LLMClient(cfg.llm)
    reply = llm.chat([{"role": "user", "content": prompt}])
    print("reply:", (reply.content or "").strip())
    print("model used:", reply.model, "| requested:", llm.model)
    if llm.model_switches:
        print("model switches:", llm.model_switches)
    print("usage:", reply.usage.as_dict())
    print("calls:", llm.call_count, "| run total:", llm.total_usage.as_dict())
