# AGENTS.md — RadarRFC

## Toolchain & Commands
- Python 3.12 via `uv` only (never `pip` or `poetry`).
- Lint & format: `uv run ruff check . --fix && uv run ruff format .`
- Type check: `uv run mypy services/`
- Unit tests: `uv run pytest <path/to/test_file.py> -q`
- Full check before finishing a task: `uv run ruff check . && uv run pytest -q`

## Architecture Invariants
- All cross-service payloads live in `shared/schemas.py` (Pydantic v2). Never duplicate schemas.
- `services/agent` calls `services/recsys` over HTTP only—no cross-service Python imports.
- Every LangGraph node returns partial state updates or `Command(update=..., goto=...)`.
- Use LangGraph 1.x `StateGraph` and `interrupt()` only. Never use `create_react_agent`, `MessageGraph`, or `ValidationNode`.
- Never place side effects (GitHub API calls, DB writes) before `interrupt()` in the same node.

## ML & Verification Rules (Strict)
- Never substitute real datasets with synthetic/random dummy data as a fallback. Raise an explicit error if data is missing.
- RecSys train/val/test splits must be strictly temporal (by event timestamp). Never random-split interaction logs.
- Every new function or graph transition requires a deterministic pytest using injected fakes (`FakeSandboxRunner`, `FakeRecSysClient`).
- Never commit `.env`, API tokens, or hardcoded credentials.
- Ask before adding new dependencies to `pyproject.toml`.