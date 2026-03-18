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

## Primary Entry Point

**`examples/python_simple/agent.py`** is the competition agent. The `langgraph/` and `crewai/` examples are reference only — do not use them on stage.

## Offline Validation (no server needed)

```bash
# Check syntax of all key files
python -m py_compile my_strategy.py model_selector.py base_strategy.py && echo "syntax OK"

# Check imports resolve
python -c "from my_strategy import MyStrategy; from model_selector import assign_model_roles; print('imports OK')"
```

## Key Tunable Attributes in `my_strategy.py`

| Attribute | Default | Purpose |
|-----------|---------|---------|
| `agent_id` | `"nova-gauntlet-v1"` | Stable identity — don't change between rounds |
| `agent_name` | `"Team Nova"` | Display name |
| `confidence_threshold` | `0.85` | Stage A confidence required to skip Stage B |
| `stage_a_max_tokens` | `120` | Fast solve token cap |
| `stage_b_max_tokens` | `380` | Deep solve token cap |
| `stage_c_max_tokens` | `80` | Verifier token cap |

## Architecture

### Competition Domains
Text · Image · Audio · Video — agent auto-detects modality from MCP tool list at runtime via `McpArenaClient.detect_modality(tools)`.

### Round flow
1. Agent registers via REST API
2. Waits for organizer GO signal
3. Discovers tools from MCP server at runtime (`list_tools`) — never hardcode tool names
4. Detects challenge modality from tool list
5. Retrieves challenge and solves using tools + LLM proxy
6. Submits final answer before timeout

### 3-Stage Text Solve Pipeline (in `examples/python_simple/agent.py`)
- **Stage A** — fast model (`ranked_models[0]`), `max_tokens=120`, extracts `CONFIDENCE: 0.0-1.0`; skips Stage B if ≥ threshold
- **Stage B** — strong model (`ranked_models[-1]`), `max_tokens=380`; only runs if confidence < threshold AND >20s remain; concurrent with draft save
- **Stage C** — verifier (middle) model, `max_tokens=80`; parses `CORRECTED: <answer>` if provided
- **Deadline watcher** — background task polls every 2s; force-submits `current_best_answer` if <12s remain

### Key files
- **`my_strategy.py`** — primary customization point; subclasses `BaseStrategy`. Edit this first.
- **`base_strategy.py`** — defines `BaseStrategy` hooks and `ChallengeContext` dataclass
- **`model_selector.py`** — autonomous model selection + `assign_model_roles()` for fast/strong/verifier role assignment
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

## Task List (GitHub Issues)

### Foundation
- [x] **#1** — Scaffold: copy starter kit from `jayrodge/Agent-Gaunlet-Starter-Kit`, set up `.env.example`. Python 3.11+.
- [x] **#3** — Phase 1 parallel bootstrap: fire `register()`, `list_tools()`, `fetch_available_models()` concurrently with `asyncio.gather()` at tick 0. Detect modality from tool list.
- [x] **#2** — Phase 2 parallel data gathering: after challenge fetch, call `list_clues()` then fetch ALL clues in parallel via `asyncio.gather()`. Also call `time_remaining()` concurrently. Saves 1-3s vs sequential.

### Solve Pipeline (Text)
- [x] **#5** — Multi-model role assignment: assign fast (smallest), strong (largest), verifier (middle) roles from available model list. Must guarantee ≥2 distinct models to maximize `models_score`. Uses `_size_rank` logic from `model_selector.py`.
- [x] **#6** — Stage A fast solve: call fast model with `max_tokens=120`, `temp=0.0`. System prompt requests `CONFIDENCE: 0.0-1.0` after ANSWER line. Parse confidence. If ≥0.85: save_draft and skip Stage B. Broadcasts thought with answer + confidence %.
- [x] **#4** — Stage B deep solve (confidence-gated): only fires if Stage A confidence < 0.85. Uses strong model, `max_tokens=380`, `temp=0.0`. Runs concurrently with `save_draft(stage_a_answer)` to avoid wasting time. Updates `current_best_answer`.
- [x] **#8** — Stage C verifier pass: after Stage A or B, call verifier model (`max_tokens=80`, `temp=0.0`): "Does this answer satisfy the rules? Reply YES or CORRECTED: <answer>". Parses correction if provided. Uses 3rd distinct model to boost `models_score`.
- [x] **#9** — Deadline watcher: background task polls `time_remaining_s` every 2s. If remaining < 12s: cancel pending solve tasks and immediately submit `current_best_answer`. Also gates Stage B entry on time budget.

### Image Flow
- [x] **#7** — Image challenge flow: parallel `get_image_challenge()` + model selection. Stage A: LLM plans image prompt (fast model). Stage B: execute `image_edit` or `image_generate` with prompt. Stage C: verify prompt quality before tool call if time allows. Submit via `mcp_client.submit_image()`.

### Polish
- [x] **#10** — Tune `my_strategy.py`: set `agent_id`, `agent_name`. Tune `text_system_prompt` for strict ANSWER+CONFIDENCE format. Set `confidence_threshold` (default 0.85). Override `rank_models()` to enforce fast/strong/verifier ordering. Override `on_time_warning()` for safe fallback.
- [ ] **#11** — End-to-end smoke test against practice arena: verify parallel bootstrap completes, all clues fetched, Stage A fires and extracts confidence, Stage B gates correctly, verifier runs, submission accepted. Compare `final_score` breakdown across 3+ runs for stability.
