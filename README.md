# agentic_sample (Codex Login 전용 실행 버전)

이 버전은 Google ADK 호출 경로를 제거하고, Codex 로그인 세션 기반(`codex login`)으로 LLM을 호출하도록 정리한 구성입니다.

## 구성 개요

- 오케스트레이터(메인 플래너): 모델 `gpt-5.3-codex`, effort `medium`
- 하위 전문 에이전트(웹/논문/SNS): 모델 `gpt-5.3-codex`, effort `low`
- `medium/low`는 모델명이 아니라 reasoning effort(응답 품질/추론 강도)입니다.
- 인증 방식: Codex CLI 로그인 세션 (`codex login`)
- 호출 레이어: `llm.provider.LLMProvider` 인터페이스 + `llm.codex_provider.CodexLLMProvider`

## 프로젝트 핵심 실행 경로

1. `start_agentic.py` → `user_entry_point.py`
2. `run_main_agent` (`agentic.py`)
3. `.env` 환경 로드 + `load_llm_config`
4. `create_codex_provider(...)`
5. `plan_with_main_agent(...)` + `execute_plan(...)`
6. `event_manager.py`에서 로컬 에이전트/툴 실행 및 협업 재조정

## 선행 조건

- Python 3.11+
- `requirements.txt` 설치
- Codex CLI 설치 및 로그인 가능

## 설치

```bash
pip install -r requirements.txt
```

## 환경 변수 세팅

운영용 `.env` 예시:

```bash
LLM_PROVIDER=codex
CODEX_ORCHESTRATOR_MODEL=gpt-5.3-codex
CODEX_SUBAGENT_MODEL=gpt-5.3-codex
CODEX_REASONING_ORCHESTRATOR=medium
CODEX_REASONING_SUBAGENTS=low
CODEX_AUTH_MODE=login
CODEX_TIMEOUT_SEC=180
CODEX_PROVIDER_RETRIES=2
CODEX_MODEL_FALLBACKS=
CODEX_CLI_COMMAND=codex
CODEX_CLI_ARGS=--skip-git-repo-check
CODEX_LOGIN_CHECK_TIMEOUT_SEC=5
CODEX_COMMAND_TIMEOUT_SEC=180
SLACK_BOT_TOKEN=...
```

### 중요

- 기존 `GOOGLE_API_KEY`가 남아있더라도 현재 실행 모드는 `LLM_PROVIDER=codex` 기준으로 Codex가 우선됩니다.
- OpenAI API 키만으로는 이 구성에서 동작하지 않습니다. Codex 로그인이 필요합니다.
- `gpt-5.3-codex`가 ChatGPT 계정에서 동작하지 않는 경우, 모델 지원 오류가 나고 기본 동작으로 폴백합니다.

## Codex 로그인(필수)

```bash
codex login
```

- 로그인 완료되지 않은 상태면 실행 시작 시 바로 종료 메시지와 함께 재로그인 안내를 표시합니다.
- 인증 실패/세션 만료 시:
  - 메시지에서 `codex login` 재실행
  - 토큰 재발급 후 재시도

## 실행

```bash
python start_agentic.py
```

슬랙 이벤트 기반 흐름은 기존대로 동작하며, 모델 라우팅만 Codex로 통일됩니다.

## 동작 모델

- 오케스트레이터 호출:
  - `CODEX_ORCHESTRATOR_MODEL`
  - `CODEX_REASONING_ORCHESTRATOR`
- 하위 에이전트 호출:
  - `CODEX_SUBAGENT_MODEL`
  - `CODEX_REASONING_SUBAGENTS`

## 체크리스트

1. `codex login` 후 실행
2. `.env` 값이 코드 모델/모드와 일치
3. Slack 토큰만 필요한 MCP/툴이 있는지 확인
4. 협업 단계에서 실패 시 재계획 메시지 출력되는지 확인
5. 긴 응답/타임아웃 시 재시도 2회, 이후 명시 오류 반환
