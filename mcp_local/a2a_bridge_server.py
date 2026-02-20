from __future__ import annotations

import argparse
import importlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

try:
    from google.adk.agents import LlmAgent
    from google.adk.runners import InMemoryRunner
    from google.genai import types
except Exception:  # pragma: no cover
    LlmAgent = None
    InMemoryRunner = None
    types = None

from config import load_codex_provider_settings, load_llm_config
from llm.codex_provider import create_codex_provider
from llm.provider import LLMProvider
from system_logger import initialize_process_logging, log_event, log_exception


BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_file() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_value(name: str, default: str) -> str:
    key = str(name).strip()
    value = str(os.environ.get(key, "")).strip()
    if not value:
        return str(default).strip()
    return value


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    key = str(name).strip()
    raw = str(os.environ.get(key, "")).strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _resolve_local_agent(module_name: str, attr_name: str) -> Tuple[str, Any, Any]:
    module = importlib.import_module(module_name)
    if not hasattr(module, attr_name):
        raise AttributeError(f"Attribute '{attr_name}' not found in module '{module_name}'.")
    agent_obj = getattr(module, attr_name)
    if isinstance(agent_obj, dict):
        name = str(agent_obj.get("name", "")).strip() or attr_name
        return name, agent_obj, module
    if LlmAgent is not None and isinstance(agent_obj, LlmAgent):
        name = str(getattr(agent_obj, "name", "")).strip() or attr_name
        return name, agent_obj, module

    raise TypeError(f"Resolved object '{module_name}.{attr_name}' must be dict metadata or LlmAgent.")


def _build_protocol_prompt() -> str:
    return (
        "Output contract: respond in JSON only.\n"
        "{\n"
        '  "assistant_text": "final answer for this step (concise and direct)",\n'
        '  "tool_calls": [\n'
        "    {\n"
        '      "tool": "tool_name",\n'
        '      "arguments": {"arg": "value"}\n'
        "    }\n"
        "  ],\n"
        '  "additional_needs": ["[TargetAgentName] request", "..."]\n'
        "}\n\n"
        "If you need tools, set tool_calls with exact tool names.\n"
    )


def _extract_json_object(text: str) -> Dict[str, Any] | None:
    stripped = str(text or "").strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        candidate = stripped[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None

    return None


def _parse_local_agent_output(raw_text: str) -> tuple[str, List[Dict[str, Any]], List[str]]:
    parsed = _extract_json_object(raw_text)
    if not isinstance(parsed, dict):
        return raw_text.strip(), [], []

    assistant_text = (
        str(parsed.get("assistant_text", "")).strip()
        or str(parsed.get("response", "")).strip()
        or str(parsed.get("text", "")).strip()
    )
    if not assistant_text:
        assistant_text = raw_text.strip()

    calls = _extract_local_tool_calls(parsed)
    additional_needs: List[str] = []
    needs_raw = parsed.get("additional_needs")
    if isinstance(needs_raw, list):
        for item in needs_raw:
            if not isinstance(item, str):
                continue
            need = item.strip()
            if need:
                additional_needs.append(need)
    elif isinstance(needs_raw, str):
        need = needs_raw.strip()
        if need:
            additional_needs.append(need)
    return assistant_text, calls, additional_needs


def _extract_local_tool_calls(parsed: Any) -> List[Dict[str, Any]]:
    if not isinstance(parsed, dict):
        return []
    candidates = parsed.get("tool_calls")
    if candidates is None:
        candidates = parsed.get("tool_call")
    if candidates is None and isinstance(parsed.get("tool"), (dict, str)):
        candidates = [parsed]

    raw_calls: List[Any] = candidates if isinstance(candidates, list) else [candidates]
    tool_calls: List[Dict[str, Any]] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict):
            continue
        tool_name = str(raw_call.get("tool") or raw_call.get("name") or "").strip()
        if not tool_name:
            continue
        args = raw_call.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            if isinstance(args, (list, tuple)):
                args = {"_args": list(args)}
            else:
                args = {"_value": args}
        tool_calls.append({"tool": tool_name, "arguments": args})
    return tool_calls


def _coerce_tool_arguments(arguments: Any) -> tuple[tuple[Any, ...], Dict[str, Any]]:
    if arguments is None:
        return (), {}
    if isinstance(arguments, dict):
        return (), arguments
    if isinstance(arguments, tuple | list):
        return tuple(arguments), {}
    return (arguments,), {}


def _get_agent_tool_functions(agent_obj: Dict[str, Any], module_obj: Any) -> Dict[str, Callable[..., Any]]:
    declared = agent_obj.get("tool_functions")
    if isinstance(declared, dict):
        return {
            str(name).strip(): func
            for name, func in declared.items()
            if str(name).strip() and callable(func)
        }

    tool_map: Dict[str, Callable[..., Any]] = {}
    for item in agent_obj.get("tools", []):
        if not isinstance(item, str):
            continue
        if not item.strip():
            continue
        name = item.strip()
        if hasattr(module_obj, name):
            candidate = getattr(module_obj, name)
            if callable(candidate):
                tool_map[name] = candidate
    return tool_map


def _run_tool_call(tool_name: str, arguments: Any, tool_functions: Dict[str, Callable[..., Any]]) -> tuple[bool, str]:
    tool_fn = tool_functions.get(tool_name)
    if not tool_fn:
        return False, f"Tool '{tool_name}' is not available for this agent."

    positional, keywords = _coerce_tool_arguments(arguments)
    try:
        if keywords and "_args" in keywords and "_value" not in keywords:
            positional = tuple(keywords.pop("_args"))
        result = tool_fn(*positional, **keywords)
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2)
        return True, str(text)
    except Exception as e:
        return False, f"Tool '{tool_name}' failed: {e}"


async def _run_local_agent(
    *,
    agent_obj: Any,
    module_obj: Any,
    provider: LLMProvider,
    agent_name: str,
    model_name: str,
    reasoning_effort: str,
    timeout_sec: int | None,
    user_input: str,
) -> str:
    if LlmAgent is not None and InMemoryRunner is not None and types is not None and isinstance(agent_obj, LlmAgent):
        runner = InMemoryRunner(agent=agent_obj, app_name=f"a2a-bridge-{agent_name}")
        log_event(
            "a2a.bridge",
            "agent_execution_started",
            {"agent": agent_name, "provider_type": "legacy_llmagent"},
            direction="outbound",
        )
        try:
            session = await runner.session_service.create_session(
                app_name=runner.app_name,
                user_id="a2a-bridge-user",
            )
            new_message = types.Content(role="user", parts=[types.Part(text=user_input)])

            chunks: List[str] = []
            async for event in runner.run_async(
                user_id=session.user_id,
                session_id=session.id,
                new_message=new_message,
            ):
                if event.content and event.content.parts:
                    text = "".join(part.text or "" for part in event.content.parts).strip()
                    if text:
                        chunks.append(text)

            response_text = "\n".join(chunks).strip() or "(No text response emitted.)"
            log_event(
                "a2a.bridge",
                "agent_execution_completed",
                {"agent": agent_name, "provider_type": "legacy_llmagent", "response": response_text},
                direction="inbound",
            )
            return response_text
        finally:
            await runner.close()

    if not isinstance(agent_obj, dict):
        raise TypeError(f"Agent '{agent_name}' is not dict metadata and cannot run in Codex bridge mode.")

    instruction = str(agent_obj.get("instruction", "")).strip()
    protocol = _build_protocol_prompt()
    system_prompt = f"{instruction}\n\n{protocol}" if instruction else protocol
    tool_names = [str(name).strip() for name in _extract_agent_tools(agent_obj) if str(name).strip()]
    tool_list_text = ", ".join(tool_names) if tool_names else "(none)"
    if tool_list_text:
        system_prompt += f"\\nAvailable tools: {tool_list_text}."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    raw = provider.generate(
        role_messages=messages,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
        timeout_sec=timeout_sec,
    ).text.strip()

    assistant_text, tool_calls, _parsed_additional_needs = _parse_local_agent_output(raw)
    tool_functions = _get_agent_tool_functions(agent_obj, module_obj)
    tool_outputs: List[str] = []
    for call in tool_calls[:8]:
        tool_name = str(call.get("tool", "")).strip()
        args = call.get("arguments", {})
        ok, output = _run_tool_call(tool_name=tool_name, arguments=args, tool_functions=tool_functions)
        if ok:
            tool_outputs.append(f"{tool_name}:\\n{output}")
        else:
            tool_outputs.append(f"{tool_name}: {output}")

    if tool_outputs:
        follow_prompt = (
            f"{user_input}\\n\\n"
            "Tool execution results:\\n"
            f"{'\\n'.join(tool_outputs)}\\n\\n"
            "Now answer the original step using these results."
        )
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": follow_prompt},
        ]
        assistant_text = provider.generate(
            role_messages=messages,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        ).text.strip()

    return assistant_text or "(No text response emitted.)"


def _extract_agent_tools(agent_obj: Dict[str, Any]) -> List[str]:
    if not isinstance(agent_obj, dict):
        return []
    names: List[str] = []
    for item in agent_obj.get("tools", []):
        if isinstance(item, str):
            candidate = item.strip()
        elif isinstance(item, dict):
            candidate = str(item.get("name", "")).strip()
        else:
            candidate = ""
        if candidate:
            names.append(candidate)
    return names


def _extract_user_text(message_payload: Dict[str, Any]) -> str:
    parts = message_payload.get("parts", [])
    if not isinstance(parts, list):
        return ""

    chunks: List[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if str(part.get("kind", "")).strip().lower() != "text":
            continue
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            chunks.append(text.strip())
    return "\n".join(chunks).strip()


def _build_agent_card(
    *,
    agent_name: str,
    description: str,
    host: str,
    port: int,
    tags: List[str],
) -> Dict[str, Any]:
    base_url = f"http://{host}:{port}"
    return {
        "name": agent_name,
        "description": description,
        "url": f"{base_url}/",
        "version": "1.0.0",
        "protocolVersion": "0.3.0",
        "preferredTransport": "JSONRPC",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "respond",
                "name": "respond",
                "description": "Handle user message and return agent response.",
                "tags": tags,
                "examples": ["Summarize this request and provide actionable result."],
                "inputModes": ["text/plain"],
                "outputModes": ["text/plain"],
            }
        ],
    }


def _jsonrpc_error_response(request_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": code,
            "message": message,
        },
    }


def create_app(
    *,
    module_name: str,
    attr_name: str,
    agent_name: str,
    agent_obj: Any,
    module_obj: Any,
    description: str,
    host: str,
    port: int,
    tags: List[str],
    provider: LLMProvider,
    model_name: str,
    reasoning_effort: str,
    timeout_sec: int | None,
) -> FastAPI:
    card_payload = _build_agent_card(
        agent_name=agent_name,
        description=description,
        host=host,
        port=port,
        tags=tags,
    )
    app = FastAPI(title=f"A2A Bridge - {agent_name}")

    @app.get("/.well-known/agent-card.json")
    async def get_agent_card() -> Dict[str, Any]:
        log_event(
            "a2a.bridge",
            "agent_card_requested",
            {"agent": agent_name, "module": module_name, "attr": attr_name},
            direction="inbound",
        )
        return card_payload

    @app.post("/")
    async def handle_jsonrpc(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(_jsonrpc_error_response(None, -32700, "Invalid JSON payload."))

        if not isinstance(payload, dict):
            return JSONResponse(_jsonrpc_error_response(None, -32600, "Invalid JSON-RPC request object."))

        request_id = payload.get("id")
        method = str(payload.get("method", "")).strip()
        if method != "message/send":
            return JSONResponse(
                _jsonrpc_error_response(request_id, -32601, f"Unsupported method: {method or '(empty)'}")
            )

        params = payload.get("params", {})
        if not isinstance(params, dict):
            return JSONResponse(_jsonrpc_error_response(request_id, -32602, "Invalid params object."))

        message_payload = params.get("message", {})
        if not isinstance(message_payload, dict):
            return JSONResponse(_jsonrpc_error_response(request_id, -32602, "Missing or invalid params.message."))

        user_input = _extract_user_text(message_payload)
        if not user_input:
            return JSONResponse(_jsonrpc_error_response(request_id, -32602, "No text part found in message."))

        log_event(
            "a2a.bridge",
            "rpc_request_received",
            {
                "agent": agent_name,
                "request_id": request_id,
                "method": method,
                "input_chars": len(user_input),
            },
            direction="inbound",
        )

        try:
            response_text = await _run_local_agent(
                agent_obj=agent_obj,
                module_obj=module_obj,
                provider=provider,
                agent_name=agent_name,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
                timeout_sec=timeout_sec,
                user_input=user_input,
            )
            result_message: Dict[str, Any] = {
                "kind": "message",
                "messageId": uuid4().hex,
                "role": "agent",
                "parts": [{"kind": "text", "text": response_text}],
            }

            context_id = message_payload.get("contextId")
            if isinstance(context_id, str) and context_id.strip():
                result_message["contextId"] = context_id
            task_id = message_payload.get("taskId")
            if isinstance(task_id, str) and task_id.strip():
                result_message["taskId"] = task_id

            response_payload = {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": result_message,
            }
            log_event(
                "a2a.bridge",
                "rpc_request_completed",
                {"agent": agent_name, "request_id": request_id},
                direction="outbound",
            )
            return JSONResponse(response_payload)
        except Exception as e:
            log_exception(
                "a2a.bridge",
                "rpc_request_failed",
                e,
                {"agent": agent_name, "request_id": request_id},
            )
            return JSONResponse(_jsonrpc_error_response(request_id, -32000, str(e)))

    return app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local LlmAgent as an A2A-compatible JSON-RPC bridge server.")
    parser.add_argument("--module", required=True, help="Python module path (e.g., agent.web_search_agent)")
    parser.add_argument("--attr", required=True, help="Agent object attribute in module")
    parser.add_argument("--name", default="", help="Override agent display name")
    parser.add_argument("--description", default="", help="Agent card description override")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, required=True, help="Bind port")
    parser.add_argument("--tags", default="local-bridge,agentic", help="Comma-separated tags for agent card skill")
    parser.add_argument("--log-level", default="info", help="uvicorn log level")
    return parser.parse_args()


def main() -> None:
    initialize_process_logging()
    _load_env_file()
    args = _parse_args()
    llm_config = load_llm_config()
    codex_provider_settings = load_codex_provider_settings()
    provider = create_codex_provider(codex_provider_settings)

    resolved_name, agent_obj, module_obj = _resolve_local_agent(args.module, args.attr)
    agent_name = args.name.strip() or resolved_name
    description = args.description.strip() or f"A2A bridge for local agent '{agent_name}'."
    tags = [token.strip() for token in str(args.tags).split(",") if token.strip()]
    if not tags:
        tags = ["local-bridge", "agentic"]

    if isinstance(agent_obj, dict):
        model_name = str(agent_obj.get("model", llm_config.subagent_model)).strip()
        reasoning_effort = str(agent_obj.get("reasoning_effort", llm_config.subagent_reasoning_effort)).strip() or llm_config.subagent_reasoning_effort
        provider_timeout_sec = llm_config.timeout_sec
    else:
        model_name = str(getattr(agent_obj, "model", llm_config.subagent_model)).strip()
        reasoning_effort = llm_config.subagent_reasoning_effort
        provider_timeout_sec = llm_config.timeout_sec

    app = create_app(
        module_name=args.module,
        attr_name=args.attr,
        agent_name=agent_name,
        agent_obj=agent_obj,
        module_obj=module_obj,
        description=description,
        host=args.host,
        port=args.port,
        tags=tags,
        provider=provider,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
        timeout_sec=provider_timeout_sec,
    )
    log_event(
        "a2a.bridge",
        "server_starting",
        {
            "agent": agent_name,
            "module": args.module,
            "attr": args.attr,
            "host": args.host,
            "port": args.port,
        },
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=str(args.log_level).lower())


if __name__ == "__main__":
    main()
