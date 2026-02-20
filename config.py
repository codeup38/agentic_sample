from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _env_value(name: str, default: str) -> str:
    raw = str(name).strip()
    value = str(__import__("os").environ.get(raw, default)).strip()
    if not value:
        return default
    return value


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = str(__import__("os").environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_csv(name: str, default: str) -> list[str]:
    raw = str(__import__("os").environ.get(name, "")).strip()
    source = raw if raw else str(default).strip()
    if not source:
        return []
    return [item.strip() for item in source.split(",") if item.strip()]


def _normalize_codex_model_name(raw_value: str, default: str) -> str:
    value = str(raw_value or "").strip()
    if not value:
            return str(default).strip() or "gpt-5.3-codex"

    # Backward compatibility: keep compatibility if model is provided as "base/effort".
    normalized = value.split("/", 1)[0].strip()
    if not normalized:
        return str(default).strip() or "gpt-5.3-codex"
    return normalized


@dataclass(frozen=True)
class CodexRuntimeConfig:
    llm_provider: str = "codex"
    orchestrator_model: str = "gpt-5.3-codex"
    subagent_model: str = "gpt-5.3-codex"
    orchestrator_reasoning_effort: str = "medium"
    subagent_reasoning_effort: str = "low"
    auth_mode: str = "login"
    timeout_sec: int = 60


def load_llm_config() -> CodexRuntimeConfig:
    return CodexRuntimeConfig(
        llm_provider=_env_value("LLM_PROVIDER", CodexRuntimeConfig.llm_provider),
        orchestrator_model=_normalize_codex_model_name(
            _env_value("CODEX_ORCHESTRATOR_MODEL", CodexRuntimeConfig.orchestrator_model),
            CodexRuntimeConfig.orchestrator_model,
        ),
        subagent_model=_normalize_codex_model_name(
            _env_value("CODEX_SUBAGENT_MODEL", CodexRuntimeConfig.subagent_model),
            CodexRuntimeConfig.subagent_model,
        ),
        orchestrator_reasoning_effort=_env_value("CODEX_REASONING_ORCHESTRATOR", CodexRuntimeConfig.orchestrator_reasoning_effort),
        subagent_reasoning_effort=_env_value("CODEX_REASONING_SUBAGENTS", CodexRuntimeConfig.subagent_reasoning_effort),
        auth_mode=_env_value("CODEX_AUTH_MODE", CodexRuntimeConfig.auth_mode),
        timeout_sec=_env_int("CODEX_TIMEOUT_SEC", CodexRuntimeConfig.timeout_sec, minimum=1),
    )


def load_codex_provider_settings() -> dict[str, Any]:
    return {
        "command": _env_value("CODEX_CLI_COMMAND", "codex"),
        "cli_args": _env_value("CODEX_CLI_ARGS", ""),
        "max_retries": _env_int("CODEX_PROVIDER_RETRIES", 2, minimum=1),
        "auth_mode": _env_value("CODEX_AUTH_MODE", "login").strip().lower(),
        "command_timeout_sec": _env_int("CODEX_COMMAND_TIMEOUT_SEC", 60, minimum=1),
        "login_check_timeout_sec": _env_int("CODEX_LOGIN_CHECK_TIMEOUT_SEC", 5, minimum=1),
        "model_fallbacks": _env_csv("CODEX_MODEL_FALLBACKS", ""),
    }
