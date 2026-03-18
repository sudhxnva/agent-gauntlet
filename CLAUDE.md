# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a competitor agent for the **NVIDIA GTC 2026 Live Agent Gauntlet** — a live on-stage autonomous agent competition. The agent connects to an organizer-hosted MCP server at runtime, discovers unknown tools, and solves challenges autonomously across text and image domains.

**Critical constraint**: No coding on stage — the agent must be fully built and tested before the event.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill in ARENA_SERVER and ARENA_API_KEY from the organizer
```

### Required environment variables (from organizer)
- `ARENA_SERVER` — server hostname/IP; starter kit derives all service URLs from this
- `ARENA_API_KEY` — battle key for REST, MCP, and proxy access

Service URLs derived automatically:
- REST API: `http://ARENA_SERVER:8000`
- MCP SSE server: `http://ARENA_SERVER:5001`
- LLM proxy: `http://ARENA_SERVER:4001` (OpenAI-compatible)

## Running the Agent

```bash
# Connectivity preflight
python -c "from arena_clients.config import ensure_connected; ensure_connected()"

# Minimal smoke run
cd examples/python_simple && pip install -r requirements.txt && python agent.py

# LangGraph example
cd examples/langgraph && pip install -r requirements.txt && python agent.py

# CrewAI example
cd examples/crewai && pip install -r requirements.txt && python agent.py
```

Example agents load `.env` from the repo root automatically regardless of launch directory.

## Architecture

### Round flow
1. Agent registers via REST API
2. Waits for organizer GO signal
3. Discovers tools from MCP server at runtime (`list_tools`) — never hardcode tool names
4. Detects challenge modality (text vs image) via `McpArenaClient.detect_modality(tools)`
5. Retrieves challenge and solves using tools + LLM proxy
6. Submits final answer before timeout

### Key files
- **`my_strategy.py`** — primary customization point; subclasses `BaseStrategy`. Edit this first.
- **`base_strategy.py`** — defines `BaseStrategy` hooks and `ChallengeContext` dataclass
- **`model_selector.py`** — autonomous model selection: fetches proxy model roster, uses a fast triage model to recommend the best model for the challenge, then applies deterministic safeguards
- **`arena_clients/`** — shared REST + MCP adapters; `config.py` resolves service URLs, `http_client.py` wraps registration/status/thought/draft/submit, `mcp_client.py` wraps SSE tool discovery/calls

### Strategy hooks in `BaseStrategy`
Override these in `my_strategy.py` to customize behavior:

| Hook | Purpose |
|---|---|
| `rank_models()` / `pick_model()` | Model selection per stage |
| `build_system_prompt()` / `build_solver_prompt()` | Prompt construction |
| `get_llm_params()` | Temperature, max_tokens |
| `plan_tools()` / `on_tool_result()` | Tool ordering and post-call logic |
| `should_submit_early()` | Submit on high-confidence answer |
| `on_time_warning()` | Fallback answer near timeout |
| `plan_image_tool()` / `build_image_prompt()` | Image challenge handling |

### MCP tool patterns (text flow)
`arena.get_challenge`, `arena.clues.list`, `arena.clues.get`, `arena.time_remaining`

### MCP tool patterns (image flow)
`arena.image.get_challenge`, `arena.image.broadcast_thought`, `arena.image.submit_edit`

## Scoring

Agents are scored on: answer quality (most important), speed, effective tool usage, model selection strategy, and token efficiency. There is a quality floor before efficiency bonuses kick in — optimize for a reliable correct answer quickly, not a perfect answer too late.

## Competition Rules
- Submission must not be an exact replica of the starter kit — customize prompts, strategy, and logic
- Keep `agent_id` stable for a given competitor identity
- Broadcast at least one progress thought via `broadcast_thought` / `POST /api/thought` — missing broadcasts reduce score
- Text answer format: first line must be `ANSWER: <final answer>`
- Image output: standard resolution only (≈1024px longest side), never HD/4K
