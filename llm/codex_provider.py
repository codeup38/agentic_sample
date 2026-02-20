from __future__ import annotations

import json
import re
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from llm.provider import LLMProvider, LLMResponse
from system_logger import log_event, log_exception


class CodexProviderError(RuntimeError):
    """Base exception for Codex provider failures."""


class CodexAuthError(CodexProviderError):
    """Raised when Codex authentication is required but missing."""


class CodexResponseError(CodexProviderError):
    """Raised when output parsing/validation fails."""


class CodexUnsupportedModelError(CodexProviderError):
    """Raised when the selected model is unsupported under current account/plan."""


def _normalize_model_name(model_name: str) -> str:
    value = str(model_name or "").strip()
    if not value:
        return value
    normalized = value.split("/", 1)[0].strip()
    return normalized or str(model_name).strip()


@dataclass(frozen=True)
class CodexProviderConfig:
    command: str = "codex"
    cli_args: str = ""
    max_retries: int = 2
    auth_mode: str = "login"
    login_check_timeout_sec: int = 5
    command_timeout_sec: int = 60


class CodexLLMProvider(LLMProvider):
    """Codex CLI based provider for chat-style calls."""

    def __init__(
        self,
        *,
        command: str = "codex",
        cli_args: str = "",
        max_retries: int = 2,
        auth_mode: str = "login",
        model_fallbacks: Sequence[str] | None = None,
        default_timeout_sec: int = 60,
        login_check_timeout_sec: int = 5,
    ) -> None:
        self._command = str(command or "codex").strip() or "codex"
        self._cli_args = str(cli_args or "").strip()
        self._max_retries = max(1, int(max_retries))
        self._auth_mode = str(auth_mode or "login").strip().lower()
        self._model_fallbacks = [
            _normalize_model_name(str(item))
            for item in (model_fallbacks or [])
            if str(item).strip()
        ]
        self._default_timeout_sec = max(1, int(default_timeout_sec))
        self._login_check_timeout_sec = max(1, int(login_check_timeout_sec))
        self._last_login_check_sec: float | None = None

    def generate(
        self,
        role_messages: Sequence[Mapping[str, str]] | str,
        model_name: str,
        reasoning_effort: str,
        tools_schema: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> LLMResponse:
        model_name = _normalize_model_name(model_name)
        if not model_name:
            raise ValueError("model_name must be a non-empty string after normalization")

        prompt = _build_prompt_text(role_messages)
        if not prompt:
            raise ValueError("role_messages must include non-empty text content")

        if tools_schema:
            prompt = _append_schema_hint(prompt, tools_schema)

        candidate_models = self._build_model_candidates(model_name=model_name)
        attempt = 0
        timeout = max(1, int(timeout_sec) if timeout_sec is not None else self._default_timeout_sec)
        max_attempts = max(1, self._max_retries)
        last_error: Exception | None = None
        for idx_model, current_model in enumerate(candidate_models, start=1):
            current_attempt = 0
            while current_attempt < max_attempts:
                current_attempt += 1
                try:
                    if self._auth_mode == "login":
                        self._assert_codex_login()
                    return self._invoke_once(
                        prompt=prompt,
                        model_name=current_model,
                        reasoning_effort=reasoning_effort,
                        timeout_sec=timeout,
                    )
                except CodexAuthError:
                    raise
                except CodexUnsupportedModelError as exc:
                    last_error = exc
                    reason = str(exc)
                    if idx_model < len(candidate_models):
                        log_event(
                            "llm.codex",
                            "unsupported_model_fallback",
                            {
                                "attempted_model": current_model,
                                "fallback_reason": reason,
                            },
                            direction="inbound",
                        )
                        break
                    raise
                except CodexResponseError as exc:
                    last_error = exc
                    if current_attempt >= max_attempts:
                        break
                    delay = min(1.5, 0.3 * (2 ** (current_attempt - 1)))
                    log_event(
                        "llm.codex",
                        "response_parse_retry",
                        {
                            "attempt": current_attempt,
                            "max_attempts": max_attempts,
                            "model": current_model,
                            "reasoning_effort": reasoning_effort,
                            "error": str(exc),
                            "delay_sec": delay,
                            "candidate_index": idx_model,
                            "candidate_total": len(candidate_models),
                        },
                        direction="inbound",
                    )
                    time.sleep(delay)
                except CodexProviderError as exc:
                    last_error = exc
                    if current_attempt >= max_attempts:
                        break
                    delay = min(1.5, 0.3 * (2 ** (current_attempt - 1)))
                    log_event(
                        "llm.codex",
                        "request_retry",
                        {
                            "attempt": current_attempt,
                            "max_attempts": max_attempts,
                            "model": current_model,
                            "reasoning_effort": reasoning_effort,
                            "error": str(exc),
                            "delay_sec": delay,
                            "candidate_index": idx_model,
                            "candidate_total": len(candidate_models),
                        },
                        direction="inbound",
                    )
                    time.sleep(delay)

        if last_error is not None:
            raise last_error
        raise CodexProviderError("Codex provider failed without returning a response.")

    def _build_model_candidates(self, model_name: str) -> list[str]:
        normalized = _normalize_model_name(model_name)
        candidates: list[str] = []
        if normalized:
            candidates.append(normalized)
        for fallback in self._model_fallbacks:
            normalized_fallback = _normalize_model_name(fallback)
            if normalized_fallback and normalized_fallback not in candidates:
                candidates.append(normalized_fallback)
        if "" not in candidates:
            candidates.append("")
        return candidates

    def _invoke_once(
        self,
        *,
        prompt: str,
        model_name: str,
        reasoning_effort: str,
        timeout_sec: int,
    ) -> LLMResponse:
        cmd = _build_cli_command(
            command=self._command,
            model_name=model_name,
            cli_args=self._cli_args,
        )

        with tempfile.TemporaryDirectory(prefix="agentic_codex_") as work_dir:
            output_path = Path(work_dir) / "codex_last_message.txt"
            process_cmd = cmd + ["--output-last-message", str(output_path)]
            env = dict(os.environ)
            run_start = time.time()

            try:
                completed = subprocess.run(
                    process_cmd,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=timeout_sec,
                    env=env,
                )
            except FileNotFoundError as exc:
                raise CodexProviderError(
                    f"Codex CLI '{self._command}' was not found. "
                    "Run `which codex` and ensure Codex is installed on PATH."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise CodexProviderError(
                    f"Codex execution timed out after {timeout_sec} seconds."
                ) from exc

            run_ms = int((time.time() - run_start) * 1000)
            stdout = (completed.stdout or "").strip()
            stderr = (completed.stderr or "").strip()

            log_event(
                "llm.codex",
                "exec_completed",
                {
                    "command": " ".join(process_cmd),
                    "model": model_name,
                    "reasoning_effort": reasoning_effort,
                    "return_code": int(completed.returncode),
                    "elapsed_ms": run_ms,
                    "stdout_chars": len(stdout),
                    "stderr_chars": len(stderr),
                },
                direction="inbound",
            )

            if completed.returncode != 0:
                output_text = stdout or stderr
                if _looks_like_auth_error(output_text):
                    raise CodexAuthError(
                        "Codex returned an authentication error. Run `codex login` and retry."
                    )
                if _looks_like_unsupported_model_error(output_text, model_name):
                    raise CodexUnsupportedModelError(
                        f"Model '{model_name}' is not supported for this Codex account. {output_text}"
                    )

                log_exception(
                    "llm.codex",
                    "exec_failed",
                    RuntimeError(output_text or "codex exec failed"),
                    {
                        "command": str(process_cmd),
                        "return_code": int(completed.returncode),
                        "stdout": stdout,
                        "stderr": stderr,
                    },
                )
                raise CodexProviderError(
                    f"Codex execution failed (code={completed.returncode}): {output_text}"
                )

            response_text = ""
            if output_path.exists():
                response_text = output_path.read_text(encoding="utf-8", errors="replace").strip()
            if not response_text:
                response_text = stdout.strip()

            if not response_text:
                raise CodexResponseError("Codex produced no parsable response text.")

            parsed = _safe_parse_response_text(response_text)
            if parsed is None and _looks_json_like(response_text):
                raise CodexResponseError(
                    "Codex response looked like JSON but could not be parsed."
                )

            usage: dict[str, Any] | None = None
            parsed_payload: dict[str, Any] | None = None
            if isinstance(parsed, dict):
                parsed_payload = parsed
                usage_candidate = parsed.get("usage")
                if isinstance(usage_candidate, dict):
                    usage = usage_candidate
                if "text" in parsed and isinstance(parsed["text"], str):
                    response_text = str(parsed["text"]).strip() or response_text

            elif isinstance(parsed, list):
                parsed_payload = {"parsed": parsed}  # type: ignore[assignment]
            elif isinstance(parsed, str):
                response_text = str(parsed).strip() or response_text
                parsed_payload = {"parsed": parsed}  # type: ignore[assignment]

            raw_payload: dict[str, Any] = {
                "command": str(process_cmd),
                "model": model_name,
                "reasoning_effort": reasoning_effort,
                "return_code": int(completed.returncode),
                "stdout": stdout,
                "stderr": stderr,
            }
            if parsed_payload is not None:
                raw_payload["parsed"] = parsed_payload

            return LLMResponse(
                text=response_text,
                usage=usage,
                raw=raw_payload,
                model=model_name,
                effort=reasoning_effort,
            )

    def _assert_codex_login(self) -> None:
        now = time.time()
        if self._last_login_check_sec is not None and now - self._last_login_check_sec < 5:
            return

        status_commands = [("login", "status"), ("auth", "status")]
        last_error: str = ""
        for first, second in status_commands:
            status_cmd = [self._command, first, second]
            try:
                completed = subprocess.run(
                    status_cmd,
                    capture_output=True,
                    text=True,
                    env=dict(os.environ),
                    timeout=self._login_check_timeout_sec,
                )
            except FileNotFoundError:
                raise CodexProviderError(
                    f"Codex CLI '{self._command}' was not found. "
                    "Install Codex and confirm the command is on PATH."
                )
            except subprocess.TimeoutExpired:
                raise CodexProviderError(
                    f"Codex login status check timed out after {self._login_check_timeout_sec} seconds."
                )

            output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).lower()
            if completed.returncode == 0 and _looks_logged_in(output):
                self._last_login_check_sec = now
                return
            if _looks_logged_out(output):
                self._last_login_check_sec = now
                raise CodexAuthError(
                    "codex login is required. Run `codex login` to set up a session and restart the process."
                )
            last_error = output.strip()

        self._last_login_check_sec = now
        if last_error:
            raise CodexAuthError(
                f"Could not verify Codex login status: {last_error or 'unknown state'}. "
                "Run `codex login` and restart."
            )
        raise CodexAuthError(
            "Codex login status is not confirmed. Run `codex login` and restart."
        )


def _build_cli_command(*, command: str, model_name: str, cli_args: str) -> list[str]:
    base = [command, "exec"]
    parsed_cli_args = shlex.split(cli_args or "")
    if "--skip-git-repo-check" not in parsed_cli_args:
        base.append("--skip-git-repo-check")
    model_name = _normalize_model_name(model_name)
    if model_name:
        base.extend(["--model", str(model_name).strip()])
    if parsed_cli_args:
        base.extend(parsed_cli_args)
    return base


def _build_prompt_text(role_messages: Sequence[Mapping[str, str]] | str) -> str:
    if isinstance(role_messages, str):
        return str(role_messages).strip()

    parts: list[str] = []
    for message in role_messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role", "user") or "user").strip().lower()
        content = str(message.get("content", "") or "").strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"SYSTEM:\n{content}")
        elif role == "assistant":
            parts.append(f"ASSISTANT:\n{content}")
        else:
            parts.append(f"USER:\n{content}")
    return "\n\n".join(parts).strip()


def _append_schema_hint(prompt: str, tools_schema: dict[str, Any]) -> str:
    schema = json.dumps(tools_schema, ensure_ascii=False)
    return f"{prompt}\n\nResponse must conform to this JSON schema:\n{schema}"


def _looks_json_like(text: str) -> bool:
    trimmed = str(text or "").strip()
    return (
        (trimmed.startswith("{") and trimmed.endswith("}"))
        or (trimmed.startswith("[") and trimmed.endswith("]"))
        or bool(re.search(r"```(?:json)?\s*\{", trimmed))
    )


def _extract_json_candidate(text: str) -> str | None:
    trimmed = str(text or "").strip()
    if not trimmed:
        return None

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", trimmed, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    if trimmed.startswith("{") and trimmed.endswith("}"):
        return trimmed

    if trimmed.startswith("[") and trimmed.endswith("]"):
        return trimmed

    start = trimmed.find("{")
    end = trimmed.rfind("}")
    if start >= 0 and end > start:
        return trimmed[start : end + 1]

    return None


def _safe_parse_response_text(text: str) -> dict[str, Any] | list[Any] | str | None:
    candidate = _extract_json_candidate(text)
    if not candidate:
        return None

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise CodexResponseError("Failed to parse Codex JSON-like response.") from exc

    if isinstance(parsed, (dict, list, str)):
        return parsed
    return None


def _looks_logged_in(status_output: str) -> bool:
    normalized = str(status_output or "").lower()
    if not normalized:
        return False
    if "not logged in" in normalized or "not authenticated" in normalized:
        return False
    if "logged in" in normalized:
        return True
    if "authenticated" in normalized and "not" not in normalized:
        return True
    if "session" in normalized and "expires" in normalized:
        return True
    return False


def _looks_logged_out(status_output: str) -> bool:
    normalized = str(status_output or "").lower()
    signals = (
        "not logged in",
        "login required",
        "not authenticated",
        "no active",
        "session expired",
        "unauthenticated",
        "please run `codex login`",
        "please run codex login",
        "sign in",
    )
    return any(signal in normalized for signal in signals)


def _looks_like_auth_error(output: str) -> bool:
    normalized = str(output or "").lower()
    return any(signal in normalized for signal in ("login required", "not logged in", "unauthorized", "authentication required"))


def _looks_like_unsupported_model_error(output: str, model_name: str) -> bool:
    normalized = str(output or "").lower()
    if not normalized:
        return False
    normalized_model = str(model_name or "").strip().lower()
    if not normalized_model:
        return False
    return (
        "not supported" in normalized
        and ("chatgpt account" in normalized or "supported" in normalized)
        and normalized_model in normalized
    )


def create_codex_provider(settings: dict[str, Any] | None = None) -> CodexLLMProvider:
    settings = settings or {}
    return CodexLLMProvider(
        command=str(settings.get("command", "codex")).strip() or "codex",
        cli_args=str(settings.get("cli_args", "")).strip(),
        max_retries=max(1, int(settings.get("max_retries", 2))),
        auth_mode=str(settings.get("auth_mode", "login")).strip().lower() or "login",
        model_fallbacks=settings.get("model_fallbacks", []),
        default_timeout_sec=max(1, int(settings.get("command_timeout_sec", 60))),
        login_check_timeout_sec=max(1, int(settings.get("login_check_timeout_sec", 5))),
    )
