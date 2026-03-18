#!/usr/bin/env python3
"""Simple Agent Gauntlet competitor agent.

This is a minimal example showing how to connect to Agent Gauntlet from any Python code.
It uses:
- HTTP client for Gauntlet coordination (REST API)
- MCP client for challenge tools
- OpenAI SDK for LLM calls via the proxy

Usage:
    cd examples/python_simple
    python agent.py

This example loads `.env` from the repository root automatically.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from arena_clients import (
    HttpArenaClient,
    McpArenaClient,
    McpArenaError,
    ensure_connected,
    get_api_base,
    get_arena_api_key,
    get_llm_api_key,
    get_mcp_url,
    get_proxy_host,
)
from base_strategy import ChallengeContext
from model_selector import fetch_available_models, select_model
from my_strategy import MyStrategy

# Use OpenAI SDK for LLM calls through the proxy.
try:
    from openai import OpenAI

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


BLANK_PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7/"
    "S7sAAAAASUVORK5CYII="
)


def extract_answer(raw_response: str) -> str:
    """Extract the answer line from the LLM response."""
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", raw_response, flags=re.DOTALL).strip()

    # Accept either "ANSWER:" or "Final answer:" on its own line.
    for line in cleaned.splitlines():
        match = re.match(
            r"^\s*(?:answer|final answer)\s*:\s*(.+?)\s*$",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            answer = match.group(1).strip().strip("`\"'")
            if answer:
                return answer

    return ""


def parse_confidence(text: str) -> float:
    """Extract CONFIDENCE: 0.XX from response text; returns 0.0 if not found."""
    match = re.search(r"CONFIDENCE\s*:\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if match:
        try:
            val = float(match.group(1))
            # Normalize: if someone writes CONFIDENCE: 85 treat it as 0.85
            if val > 1.0:
                val = val / 100.0
            return min(max(val, 0.0), 1.0)
        except ValueError:
            pass
    return 0.0


def _build_context(
    *,
    challenge_type: str,
    description: str,
    rules: str,
    clues: list[str] | None = None,
    max_time_s: int = 0,
    available_models: list[str] | None = None,
    time_remaining_s: float = 0.0,
    tokens_used: int = 0,
    image_url: str | None = None,
) -> ChallengeContext:
    return ChallengeContext(
        challenge_type=challenge_type,
        difficulty="unknown",
        challenge_text=description,
        description=description,
        rules=rules,
        clues=list(clues or []),
        time_remaining_s=time_remaining_s,
        max_time_s=max_time_s,
        available_models=list(available_models or []),
        tools_used=[],
        tokens_used=tokens_used,
        required_tools=[],
        image_url=image_url,
    )


def _coerce_nonnegative_int(value: object, default: int = 0) -> int:
    try:
        return max(0, int(value if value is not None else default))
    except (TypeError, ValueError):
        return default


def _resolve_usage_scope() -> str | None:
    scope_value = str(os.getenv("ARENA_USAGE_SCOPE") or "").strip()
    return scope_value or None


def _build_proxy_headers(agent_id: str, usage_scope: str | None = None) -> dict[str, str]:
    headers = {"X-Agent-ID": agent_id}
    scope_value = str(usage_scope or "").strip()
    if scope_value:
        headers["X-Round-ID"] = scope_value
    return headers


def _fetch_proxy_usage(
    llm_host: str,
    api_key: str,
    agent_id: str,
    scope_id: str | None = None,
) -> dict[str, int] | None:
    """Best-effort fetch of proxy usage for one agent, scoped when possible."""
    if not llm_host or not api_key or not agent_id:
        return None
    encoded_agent_id = quote(agent_id, safe="")

    def _read_usage(url: str) -> dict[str, int] | None:
        request = Request(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            method="GET",
        )
        with urlopen(request, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None
        return {
            "prompt_tokens": _coerce_nonnegative_int(usage.get("prompt_tokens")),
            "completion_tokens": _coerce_nonnegative_int(usage.get("completion_tokens")),
            "total_tokens": _coerce_nonnegative_int(usage.get("total_tokens")),
        }

    if scope_id:
        encoded_scope_id = quote(scope_id, safe="")
        scoped_url = f"{llm_host.rstrip('/')}/usage/{encoded_scope_id}/{encoded_agent_id}"
        try:
            return _read_usage(scoped_url)
        except HTTPError as exc:
            if exc.code not in {400, 404}:
                raise

    aggregate_url = f"{llm_host.rstrip('/')}/usage/{encoded_agent_id}"
    return _read_usage(aggregate_url)


def _build_live_metrics(model_name: str, usage: dict[str, int] | None, elapsed_ms: int) -> dict[str, object]:
    usage = usage or {}
    prompt_tokens = _coerce_nonnegative_int(usage.get("prompt_tokens"))
    completion_tokens = _coerce_nonnegative_int(usage.get("completion_tokens"))
    total_tokens = _coerce_nonnegative_int(usage.get("total_tokens"))
    return {
        "model_name": str(model_name or "").strip(),
        "total_tokens": str(total_tokens),
        "prompt_tokens": str(prompt_tokens),
        "completion_tokens": str(completion_tokens),
        "total_time_ms": int(max(0, elapsed_ms)),
    }


async def solve_challenge(
    challenge,
    clues: list[str],
    llm_client,
    model_name: str,
    strategy: MyStrategy,
    ctx: ChallengeContext,
    *,
    http_client=None,
    agent_id: str = "",
    broadcast_thought: bool = True,
    stage_override: dict | None = None,
):
    """Solve the challenge using the selected LLM model.

    When http_client and agent_id are provided, streams reasoning to the arena in real time.

    Args:
        stage_override: Optional dict with keys 'max_tokens' and/or 'temperature'
            that override the strategy's default LLM params.

    Returns:
        tuple: (extracted_answer, raw_response, model_name, usage_dict, ttft_ms, total_time_ms)
    """

    _ = challenge
    _ = clues
    prompt = strategy.build_solver_prompt(ctx)
    system_msg = strategy.build_system_prompt(ctx)
    llm_params = strategy.get_llm_params(ctx)
    max_tokens = int(llm_params.get("max_tokens", 1024))
    temperature = float(llm_params.get("temperature", 0.0))

    # Apply stage overrides when provided
    if stage_override:
        if "max_tokens" in stage_override:
            max_tokens = int(stage_override["max_tokens"])
        if "temperature" in stage_override:
            temperature = float(stage_override["temperature"])

    # Track timing
    start_ms = time.time() * 1000
    ttft_ms = 0
    raw_content_parts = []
    pending_broadcast = ""
    _BROADCAST_CHUNK = 80  # chars before sending a thought

    def _flush_broadcast(force: bool = False) -> None:
        nonlocal pending_broadcast
        if not http_client or not agent_id or not broadcast_thought:
            return
        if force or len(pending_broadcast) >= _BROADCAST_CHUNK or "\n" in pending_broadcast:
            chunk = pending_broadcast.strip()
            pending_broadcast = ""
            if chunk:
                try:
                    http_client.broadcast_thought(agent_id, chunk[:300])
                except Exception:
                    pass

    stream_enabled = os.getenv("LLM_STREAM", "1").lower() not in {"0", "false", "no"}
    usage = None
    if stream_enabled and http_client and agent_id:
        # Stream and broadcast in real time
        try:
            stream = llm_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            header_sent = False
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    content = delta.content or ""
                    reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
                    text = reasoning or content
                    if text:
                        if not ttft_ms:
                            ttft_ms = int(time.time() * 1000 - start_ms)
                        raw_content_parts.append(text)
                        if broadcast_thought:
                            if not header_sent:
                                http_client.broadcast_thought(agent_id, "💭 LLM Reasoning:")
                                header_sent = True
                            pending_broadcast += text
                            _flush_broadcast()
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = chunk.usage
            _flush_broadcast(force=True)
        except Exception as e:
            stream_enabled = False
            raw_content_parts = []
            if "stream" in str(e).lower() or "Stream" in str(e):
                pass  # Fall through to non-streaming
            else:
                raise

    if not stream_enabled or not raw_content_parts:
        # Non-streaming fallback
        response = llm_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        raw_content = response.choices[0].message.content or ""
        usage = response.usage
        ttft_ms = ttft_ms or getattr(response, "ttft_ms", 0) or int((time.time() * 1000 - start_ms) * 0.1)
    else:
        raw_content = "".join(raw_content_parts)

    total_time_ms = int(time.time() * 1000 - start_ms)
    answer = extract_answer(raw_content)
    if not answer:
        strict_system_msg = (
            "Return only one line in exact format: ANSWER: <final answer>. "
            "No preamble, no tags, no explanation, no additional lines."
        )
        try:
            strict_response = llm_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": strict_system_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=min(temperature, 0.0),
                stream=False,
            )
            raw_content = strict_response.choices[0].message.content or ""
            usage = strict_response.usage
            total_time_ms = int(time.time() * 1000 - start_ms)
            answer = extract_answer(raw_content)
        except Exception:
            pass

    usage_dict = {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
    }
    if not usage_dict["total_tokens"] and raw_content:
        usage_dict["total_tokens"] = len(raw_content.split()) * 2  # rough estimate
    ttft_ms = ttft_ms or int(total_time_ms * 0.1)

    return answer, raw_content, model_name, usage_dict, ttft_ms, total_time_ms


async def _deadline_watcher(
    mcp_client: McpArenaClient,
    agent_id: str,
    http_client: HttpArenaClient,
    get_current_best: callable,
    solve_tasks: list[asyncio.Task],
    stop_event: asyncio.Event,
    time_remaining_ref: list[float],
) -> None:
    """Background task that polls time_remaining every 2s.

    If time_remaining_s < 12, cancel all pending solve tasks and immediately
    submit current_best_answer. Updates time_remaining_ref[0] in place so
    the main flow can gate Stage B entry.
    """
    while not stop_event.is_set():
        try:
            await asyncio.sleep(2.0)
            if stop_event.is_set():
                break
            time_info = await mcp_client.time_remaining(agent_id)
            remaining = float(time_info.get("time_remaining_s", 0.0))
            time_remaining_ref[0] = remaining
            if remaining < 12.0:
                print(f"   [deadline_watcher] Time critical ({remaining:.1f}s)! Cancelling solve tasks...")
                for task in solve_tasks:
                    if not task.done():
                        task.cancel()
                best = get_current_best()
                if best:
                    try:
                        http_client.broadcast_thought(agent_id, f"[deadline] Submitting best answer: {best[:80]}")
                        http_client.save_draft(agent_id, best, "deadline watcher emergency save")
                    except Exception:
                        pass
                stop_event.set()
                break
        except asyncio.CancelledError:
            break
        except Exception:
            # Non-fatal; keep polling
            pass


async def main():
    """Main agent loop."""
    strategy = MyStrategy()
    agent_id = (
        os.getenv("AGENT_ID")
        or str(getattr(strategy, "agent_id", "")).strip()
        or "simple-agent"
    ).strip()
    agent_name = (
        os.getenv("AGENT_NAME")
        or str(getattr(strategy, "agent_name", "")).strip()
        or "Team Nova"
    ).strip()
    os.environ["AGENT_ID"] = agent_id
    os.environ["AGENT_NAME"] = agent_name
    print(f"🤖 {agent_name} starting...")
    print(f"   Agent ID: {agent_id}")

    ensure_connected()

    # Initialize clients
    api_base = get_api_base()
    mcp_url = get_mcp_url()
    llm_host = get_proxy_host()
    api_key = get_arena_api_key()
    llm_api_key = get_llm_api_key()

    print(f"   API: {api_base}")
    print(f"   MCP: {mcp_url}")
    print(f"   LLM: {llm_host}")
    print()

    # HTTP client for Gauntlet coordination
    http_client = HttpArenaClient(api_base=api_base, api_key=api_key)

    if not HAS_OPENAI:
        raise RuntimeError("Missing dependency: openai. Install with `pip install openai`.")

    async with McpArenaClient(mcp_url) as mcp_client:

        # ── Phase 1: Parallel bootstrap ─────────────────────────────────────
        # Fire register(), list_tools(), and fetch_available_models() concurrently.
        print("📝 Bootstrapping (parallel)...")
        session_result, tools, available_models_bootstrap = await asyncio.gather(
            asyncio.to_thread(http_client.register, agent_id, agent_name),
            mcp_client.list_tools(),
            asyncio.to_thread(fetch_available_models, llm_host, llm_api_key),
        )
        session = session_result
        tools = tools
        print(f"   Session: {session.session_id}")
        print(f"   Status: {session.status}")

        modality = McpArenaClient.detect_modality(tools)
        usage_scope = http_client.fetch_usage_scope() or _resolve_usage_scope()
        if usage_scope:
            os.environ["ARENA_USAGE_SCOPE"] = usage_scope

        live_prompt_tokens = 0
        live_completion_tokens = 0
        live_total_tokens = 0
        active_model_name = ""
        metrics_started_ms = 0.0
        reporter_stop = asyncio.Event()
        metrics_task: asyncio.Task | None = None

        def _elapsed_metrics_ms() -> int:
            if metrics_started_ms <= 0:
                return 0
            return int(max(0.0, time.time() * 1000 - metrics_started_ms))

        async def _refresh_live_usage() -> None:
            nonlocal live_prompt_tokens, live_completion_tokens, live_total_tokens
            try:
                usage = await asyncio.to_thread(
                    _fetch_proxy_usage,
                    llm_host,
                    llm_api_key,
                    agent_id,
                    usage_scope,
                )
            except Exception:
                usage = None
            if not isinstance(usage, dict):
                return
            live_prompt_tokens = _coerce_nonnegative_int(usage.get("prompt_tokens"))
            live_completion_tokens = _coerce_nonnegative_int(usage.get("completion_tokens"))
            live_total_tokens = _coerce_nonnegative_int(usage.get("total_tokens"))

        async def _push_live_status(status: str = "running") -> None:
            await _refresh_live_usage()
            try:
                await asyncio.to_thread(
                    http_client.update_status,
                    agent_id,
                    status,
                    _build_live_metrics(
                        active_model_name,
                        {
                            "prompt_tokens": live_prompt_tokens,
                            "completion_tokens": live_completion_tokens,
                            "total_tokens": live_total_tokens,
                        },
                        _elapsed_metrics_ms(),
                    ),
                )
            except Exception:
                return

        async def _runtime_metrics_reporter() -> None:
            while not reporter_stop.is_set():
                await _push_live_status("running")
                try:
                    await asyncio.wait_for(reporter_stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

        async def _start_metrics_reporter(model_name: str) -> None:
            nonlocal active_model_name, metrics_started_ms, metrics_task
            active_model_name = str(model_name or "").strip()
            metrics_started_ms = time.time() * 1000
            reporter_stop.clear()
            await _push_live_status("running")
            metrics_task = asyncio.create_task(_runtime_metrics_reporter())

        async def _stop_metrics_reporter() -> None:
            reporter_stop.set()
            if metrics_task is not None:
                try:
                    await asyncio.wait_for(metrics_task, timeout=2.0)
                except Exception:
                    if not metrics_task.done():
                        metrics_task.cancel()
            await _push_live_status("running")

        # ── Image flow ───────────────────────────────────────────────────────
        if modality == "image":
            challenge = None
            while True:
                try:
                    challenge = await mcp_client.get_image_challenge(agent_id)
                    break
                except McpArenaError as e:
                    message = str(e).lower()
                    if "locked" in message or "waiting for organizer" in message:
                        print("   Lobby open; waiting for organizer to start battle...")
                        await asyncio.sleep(3.0)
                    else:
                        raise
            print(f"   Type: {challenge.challenge_type}")
            print(f"   Puzzle: {challenge.puzzle_id}")
            print(f"   Time limit: {challenge.max_time_s}s")
            usage_scope = http_client.fetch_usage_scope() or _resolve_usage_scope()
            if usage_scope:
                os.environ["ARENA_USAGE_SCOPE"] = usage_scope

            # Run fetch_available_models concurrently with building context if needed.
            # Since we already fetched models in Phase 1, reuse them; but re-fetch
            # concurrently with any other setup to keep the pattern fresh.
            available_models = available_models_bootstrap or await asyncio.to_thread(
                fetch_available_models, llm_host, llm_api_key
            )

            image_rules = "\n".join(
                part
                for part in (challenge.prompt, challenge.reference_notes)
                if isinstance(part, str) and part.strip()
            )
            image_prompt = (challenge.prompt or challenge.description or "").strip()
            image_ctx = _build_context(
                challenge_type=challenge.challenge_type,
                description=challenge.description,
                rules=image_rules,
                max_time_s=challenge.max_time_s,
                available_models=available_models,
                image_url=challenge.input_image_uri or None,
            )
            ranked_models = strategy.rank_models(image_ctx, available_models)
            model_name = strategy.pick_model("solve", ranked_models, image_ctx)
            if model_name not in available_models:
                model_name = select_model(
                    challenge_type=challenge.challenge_type,
                    challenge_description=challenge.description,
                    challenge_rules=image_rules,
                    max_time_s=challenge.max_time_s,
                    available_models=available_models,
                    proxy_host=llm_host,
                    api_key=llm_api_key,
                )
            print(f"   Selected model: {model_name}")
            http_client.broadcast_thought(agent_id, f"Selected planner model: {model_name}")
            await _start_metrics_reporter(model_name)

            start_ms = time.time() * 1000

            # Check time remaining before doing prompt refinement
            time_info_img = await mcp_client.time_remaining(agent_id)
            img_time_remaining = float(time_info_img.get("time_remaining_s", 0.0))

            prompt_text = strategy.build_image_prompt(image_ctx).strip() or image_prompt

            # If time allows (> 30s), run a quick LLM call with the fast model to
            # generate an improved/refined prompt before calling the image tool.
            if img_time_remaining > 30.0 and ranked_models:
                fast_model_img = ranked_models[0]
                llm_client_img = OpenAI(
                    base_url=llm_host,
                    api_key=llm_api_key,
                    default_headers=_build_proxy_headers(agent_id, usage_scope),
                )
                try:
                    refinement_system = (
                        "You are an expert image prompt engineer for AI image generation. "
                        "Given an image task description and rules, output a single refined, "
                        "detailed prompt for the image tool. Be specific about style, "
                        "composition, and key elements. Keep it under 150 words. "
                        "Output only the refined prompt, no preamble."
                    )
                    refinement_user = (
                        f"Task: {challenge.description}\n"
                        f"Rules: {image_rules}\n"
                        f"Original prompt: {prompt_text}\n\n"
                        "Output the refined image prompt:"
                    )
                    refine_resp = await asyncio.to_thread(
                        lambda: llm_client_img.chat.completions.create(
                            model=fast_model_img,
                            messages=[
                                {"role": "system", "content": refinement_system},
                                {"role": "user", "content": refinement_user},
                            ],
                            max_tokens=180,
                            temperature=0.0,
                        )
                    )
                    refined = (refine_resp.choices[0].message.content or "").strip()
                    if refined:
                        prompt_text = refined
                        http_client.broadcast_thought(agent_id, f"Refined prompt: {refined[:120]}")
                except Exception as e:
                    print(f"   [image] Prompt refinement failed: {e}")

            image_tools = [
                tool_name
                for tool_name in ("image_edit", "image_generate", "image_analyze")
                if tool_name in tools
            ]
            selected_tool = strategy.plan_image_tool(image_ctx, image_tools)
            tool_result: dict = {}
            if (
                selected_tool == "image_edit"
                and challenge.input_image_uri
                and "image_edit" in image_tools
            ):
                print("   Using image_edit tool")
                tool_result = await mcp_client.call_tool(
                    "image_edit",
                    {
                        "image_uri": challenge.input_image_uri,
                        "prompt": prompt_text,
                        "agent_id": agent_id,
                    },
                )
            elif selected_tool == "image_generate" and "image_generate" in image_tools:
                print("   Using image_generate tool")
                tool_result = await mcp_client.call_tool(
                    "image_generate",
                    {"prompt": prompt_text, "agent_id": agent_id},
                )
            elif (
                selected_tool == "image_analyze"
                and challenge.input_image_uri
                and "image_analyze" in image_tools
            ):
                print("   Using image_analyze tool (no image output tool available)")
                tool_result = await mcp_client.call_tool(
                    "image_analyze",
                    {
                        "image_uri": challenge.input_image_uri,
                        "question": prompt_text,
                        "agent_id": agent_id,
                    },
                )
                analysis_text = str(tool_result.get("text") or "").strip()
                if analysis_text:
                    http_client.broadcast_thought(
                        agent_id,
                        f"Image analysis: {analysis_text[:180]}",
                    )
            elif challenge.input_image_uri and "image_edit" in image_tools:
                selected_tool = "image_edit"
                tool_result = await mcp_client.call_tool(
                    "image_edit",
                    {
                        "image_uri": challenge.input_image_uri,
                        "prompt": prompt_text,
                        "agent_id": agent_id,
                    },
                )
            elif "image_generate" in image_tools:
                selected_tool = "image_generate"
                tool_result = await mcp_client.call_tool(
                    "image_generate",
                    {"prompt": prompt_text, "agent_id": agent_id},
                )

            if tool_result.get("error"):
                print(f"   Tool warning: {tool_result.get('error')}")

            output_image_uri = str(tool_result.get("image_uri") or "").strip()
            if not output_image_uri and challenge.input_image_uri:
                output_image_uri = challenge.input_image_uri
            if not output_image_uri:
                output_image_uri = BLANK_PNG_DATA_URI

            # Stage C verify for image: if time > 15s, call verifier model to check
            # if the image prompt was good quality.
            time_info_img2 = await mcp_client.time_remaining(agent_id)
            img_time_after_tool = float(time_info_img2.get("time_remaining_s", 0.0))
            if img_time_after_tool > 15.0 and ranked_models:
                verifier_idx = len(ranked_models) // 2
                verifier_model_img = ranked_models[verifier_idx] if len(ranked_models) > verifier_idx else ranked_models[0]
                fast_model_img = ranked_models[0]
                if verifier_model_img != fast_model_img:
                    try:
                        llm_client_verify = OpenAI(
                            base_url=llm_host,
                            api_key=llm_api_key,
                            default_headers=_build_proxy_headers(agent_id, usage_scope),
                        )
                        verify_system = (
                            "You are an image prompt quality checker. "
                            "Reply YES if the prompt is clear, specific, and likely to produce "
                            "a good result for the task. Reply IMPROVED: <better prompt> if it "
                            "can be significantly improved. Be concise."
                        )
                        verify_user = (
                            f"Task: {challenge.description}\n"
                            f"Rules: {image_rules}\n"
                            f"Prompt used: {prompt_text}\n\n"
                            "Is this prompt good quality? Reply YES or IMPROVED: <prompt>"
                        )
                        verify_resp = await asyncio.to_thread(
                            lambda: llm_client_verify.chat.completions.create(
                                model=verifier_model_img,
                                messages=[
                                    {"role": "system", "content": verify_system},
                                    {"role": "user", "content": verify_user},
                                ],
                                max_tokens=100,
                                temperature=0.0,
                            )
                        )
                        verify_text = (verify_resp.choices[0].message.content or "").strip()
                        http_client.broadcast_thought(agent_id, f"[img verifier] {verify_text[:120]}")
                    except Exception as e:
                        print(f"   [image] Stage C verify failed: {e}")

            total_time_ms = int(time.time() * 1000 - start_ms)
            await _stop_metrics_reporter()
            image_submit_result = await mcp_client.submit_image(
                agent_id=agent_id,
                image_uri=output_image_uri,
                client_metrics={
                    "model_name": model_name,
                    "planner_tool": selected_tool,
                    "total_tokens": str(live_total_tokens),
                    "prompt_tokens": str(live_prompt_tokens),
                    "completion_tokens": str(live_completion_tokens),
                    "ttft_ms": 0,
                    "total_time_ms": total_time_ms,
                },
                rationale="simple_agent dynamic image flow",
            )
            print(f"   Image submission: {image_submit_result}")
            print("\n✅ Agent completed!")
            return

        # ── Text flow ────────────────────────────────────────────────────────
        # Wait for organizer to start (challenge is locked while lobby is open)
        challenge = None
        while True:
            try:
                challenge = await mcp_client.get_challenge(agent_id)
                break
            except McpArenaError as e:
                message = str(e).lower()
                if "locked" in message or "waiting for organizer" in message:
                    print("   Lobby open; waiting for organizer to start battle...")
                    await asyncio.sleep(3.0)
                else:
                    raise
        print(f"   Type: {challenge.challenge_type}")
        print(f"   Puzzle: {challenge.puzzle_id}")
        print(f"   Time limit: {challenge.max_time_s}s")
        usage_scope = http_client.fetch_usage_scope() or _resolve_usage_scope()
        if usage_scope:
            os.environ["ARENA_USAGE_SCOPE"] = usage_scope
        llm_client = OpenAI(
            base_url=llm_host,
            api_key=llm_api_key,
            default_headers=_build_proxy_headers(agent_id, usage_scope),
        )
        print("   LLM: Enabled")
        print()

        # Use models fetched in Phase 1 bootstrap; fall back to fresh fetch if empty.
        available_models = available_models_bootstrap or await asyncio.to_thread(
            fetch_available_models, llm_host, llm_api_key
        )
        model_ctx = _build_context(
            challenge_type=challenge.challenge_type,
            description=challenge.description,
            rules=challenge.rules,
            max_time_s=challenge.max_time_s,
            available_models=available_models,
        )
        ranked_models = strategy.rank_models(model_ctx, available_models)
        model_name = strategy.pick_model("solve", ranked_models, model_ctx)
        if model_name not in available_models:
            model_name = select_model(
                challenge_type=challenge.challenge_type,
                challenge_description=challenge.description,
                challenge_rules=challenge.rules,
                max_time_s=challenge.max_time_s,
                available_models=available_models,
                proxy_host=llm_host,
                api_key=llm_api_key,
            )
        print(f"   Selected model: {model_name}")
        await _start_metrics_reporter(model_name)

        # Broadcast thought
        http_client.broadcast_thought(agent_id, "Reading challenge and clues...")

        # ── Phase 2: Parallel data gathering ────────────────────────────────
        # Fetch list_clues and time_remaining concurrently, then fetch all
        # individual clues in parallel.
        print("\n📖 Reading clues (parallel)...")
        clue_ids_result, time_info_initial = await asyncio.gather(
            mcp_client.list_clues(agent_id),
            mcp_client.time_remaining(agent_id),
        )
        clue_ids = clue_ids_result
        time_remaining_s_initial = float(time_info_initial.get("time_remaining_s", 0.0))

        # time_remaining_ref[0] will be updated in-place by the deadline watcher.
        time_remaining_ref = [time_remaining_s_initial]

        clues = []
        if clue_ids:
            clue_objects = await asyncio.gather(
                *[mcp_client.get_clue(clue_id, agent_id) for clue_id in clue_ids]
            )
            clues = [clue.text for clue in clue_objects]
            for i, clue_text in enumerate(clues):
                print(f"   Clue {i}: {clue_text[:50]}...")
        if not clues:
            clues = [str(clue_text) for clue_text in challenge.clues]

        # Broadcast thought
        http_client.broadcast_thought(agent_id, f"Analyzing {len(clues)} clues...")

        # Save draft (backup)
        http_client.save_draft(agent_id, "Working on solution...")

        # ── Build solve context ──────────────────────────────────────────────
        print("\n🧠 Solving (multi-stage pipeline)...")
        solve_ctx = _build_context(
            challenge_type=challenge.challenge_type,
            description=challenge.description,
            rules=challenge.rules,
            clues=clues,
            max_time_s=challenge.max_time_s,
            available_models=ranked_models,
        )

        # ── State shared across stages ───────────────────────────────────────
        current_best_answer: str = ""
        ttft_ms: int = 0
        total_time_ms: int = 0
        usage: dict = {}
        deadline_stop = asyncio.Event()
        active_solve_tasks: list[asyncio.Task] = []

        def _get_current_best() -> str:
            return current_best_answer

        # ── Start deadline watcher ───────────────────────────────────────────
        deadline_task = asyncio.create_task(
            _deadline_watcher(
                mcp_client=mcp_client,
                agent_id=agent_id,
                http_client=http_client,
                get_current_best=_get_current_best,
                solve_tasks=active_solve_tasks,
                stop_event=deadline_stop,
                time_remaining_ref=time_remaining_ref,
            )
        )

        # ── Stage A: Fast solve ──────────────────────────────────────────────
        fast_model = ranked_models[0] if ranked_models else model_name
        print(f"   [Stage A] Fast solve with model: {fast_model}")

        try:
            (
                answer_a,
                raw_response_a,
                _model_a,
                usage_a,
                ttft_ms_a,
                total_time_ms_a,
            ) = await solve_challenge(
                challenge,
                clues,
                llm_client,
                fast_model,
                strategy,
                solve_ctx,
                http_client=http_client,
                agent_id=agent_id,
                broadcast_thought=True,
                stage_override={"max_tokens": 120, "temperature": 0.0},
            )
        except asyncio.CancelledError:
            # Deadline watcher cancelled us; fall through to submission
            answer_a = current_best_answer
            raw_response_a = ""
            usage_a = {}
            ttft_ms_a = 0
            total_time_ms_a = 0

        confidence_a = parse_confidence(raw_response_a)
        print(f"   [Stage A] Answer: {answer_a!r} | Confidence: {confidence_a:.2f}")

        if answer_a:
            current_best_answer = answer_a
            ttft_ms = ttft_ms_a
            total_time_ms = total_time_ms_a
            usage = usage_a
            model_name = fast_model

        # Broadcast answer + confidence
        http_client.broadcast_thought(
            agent_id,
            f"Stage A answer: {answer_a!r} (confidence {confidence_a * 100:.0f}%)",
        )

        confidence_threshold = float(getattr(strategy, "confidence_threshold", 0.85))
        skip_stage_b = confidence_a >= confidence_threshold

        if skip_stage_b:
            print(f"   [Stage A] High confidence ({confidence_a:.2f} >= {confidence_threshold}); skipping Stage B.")
            # Save draft immediately
            http_client.save_draft(agent_id, current_best_answer, "Stage A high-confidence solution")
        else:
            # ── Stage B: Deep solve (confidence-gated) ───────────────────────
            stage_b_time = time_remaining_ref[0]
            if stage_b_time > 20.0:
                strong_model = ranked_models[-1] if ranked_models else model_name
                print(f"   [Stage B] Deep solve with model: {strong_model} (time remaining: {stage_b_time:.1f}s)")

                async def _save_draft_async(ans: str) -> None:
                    try:
                        await asyncio.to_thread(
                            http_client.save_draft, agent_id, ans, "Stage B in-progress save"
                        )
                    except Exception:
                        pass

                async def _solve_stage_b() -> tuple:
                    return await solve_challenge(
                        challenge,
                        clues,
                        llm_client,
                        strong_model,
                        strategy,
                        solve_ctx,
                        http_client=http_client,
                        agent_id=agent_id,
                        broadcast_thought=False,
                        stage_override={"max_tokens": 380, "temperature": 0.0},
                    )

                stage_b_task = asyncio.create_task(_solve_stage_b())
                active_solve_tasks.append(stage_b_task)

                try:
                    results_b = await asyncio.gather(
                        stage_b_task,
                        _save_draft_async(current_best_answer),
                        return_exceptions=True,
                    )
                    stage_b_result = results_b[0]
                    if isinstance(stage_b_result, BaseException):
                        print(f"   [Stage B] Failed: {stage_b_result}")
                    else:
                        (
                            answer_b,
                            raw_response_b,
                            _model_b,
                            usage_b,
                            ttft_ms_b,
                            total_time_ms_b,
                        ) = stage_b_result
                        print(f"   [Stage B] Answer: {answer_b!r}")
                        if answer_b:
                            current_best_answer = answer_b
                            ttft_ms = ttft_ms_b
                            total_time_ms = total_time_ms_b
                            usage = usage_b
                            model_name = strong_model
                        http_client.broadcast_thought(
                            agent_id, f"Stage B answer: {current_best_answer!r}"
                        )
                except asyncio.CancelledError:
                    print("   [Stage B] Cancelled by deadline watcher.")
            else:
                print(f"   [Stage B] Skipped (only {stage_b_time:.1f}s remaining).")
                http_client.save_draft(agent_id, current_best_answer, "Stage A solution (Stage B skipped)")

        # ── Stage C: Verifier ────────────────────────────────────────────────
        # Use middle model as verifier; skip if it's the same as the fast model.
        if ranked_models:
            mid_idx = len(ranked_models) // 2
            verifier_model = ranked_models[mid_idx] if len(ranked_models) > 1 else ranked_models[0]
        else:
            verifier_model = fast_model

        verify_time = time_remaining_ref[0]
        if verifier_model != fast_model and current_best_answer and verify_time > 8.0:
            print(f"   [Stage C] Verifying with model: {verifier_model}")
            try:
                verify_response = await asyncio.to_thread(
                    lambda: llm_client.chat.completions.create(
                        model=verifier_model,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are an answer verifier. Reply YES if the answer is correct "
                                    "and follows the rules, or CORRECTED: <better answer> if it needs "
                                    "fixing. Be concise."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Challenge rules: {challenge.rules}\n\n"
                                    f"Proposed answer: {current_best_answer}\n\n"
                                    "Does this answer satisfy the rules? Reply YES or CORRECTED: <answer>"
                                ),
                            },
                        ],
                        max_tokens=80,
                        temperature=0.0,
                    )
                )
                verify_text = (verify_response.choices[0].message.content or "").strip()
                print(f"   [Stage C] Verifier response: {verify_text!r}")
                http_client.broadcast_thought(agent_id, f"Verifier: {verify_text[:120]}")
                if verify_text.upper().startswith("CORRECTED:"):
                    corrected = verify_text[len("CORRECTED:"):].strip()
                    if corrected:
                        print(f"   [Stage C] Correcting answer to: {corrected!r}")
                        current_best_answer = corrected
            except asyncio.CancelledError:
                print("   [Stage C] Cancelled by deadline watcher.")
            except Exception as e:
                print(f"   [Stage C] Verifier failed: {e}")
        else:
            print(f"   [Stage C] Skipped (verifier == fast model, or no answer, or low time).")

        # Stop deadline watcher now that solve pipeline is done
        deadline_stop.set()
        try:
            await asyncio.wait_for(deadline_task, timeout=3.0)
        except Exception:
            if not deadline_task.done():
                deadline_task.cancel()

        # Ensure we have something to submit
        answer = current_best_answer
        if not answer:
            print("   No valid ANSWER format found; using last line as fallback.")
            lines = (raw_response_a or "").strip().splitlines()
            last_line = lines[-1].strip().strip("`\"'") if lines else ""
            answer = last_line if last_line and len(last_line) < 400 else "unknown"

        # Save draft with extracted answer as backup
        http_client.save_draft(agent_id, answer, "LLM solution")
        http_client.broadcast_thought(agent_id, f"Answer: {answer}")

        # Check time remaining
        time_info = await mcp_client.time_remaining(agent_id)
        remaining_s = float(time_info.get("time_remaining_s", 0.0))
        submit_ctx = _build_context(
            challenge_type=challenge.challenge_type,
            description=challenge.description,
            rules=challenge.rules,
            clues=clues,
            max_time_s=challenge.max_time_s,
            available_models=ranked_models,
            time_remaining_s=remaining_s,
            tokens_used=usage.get("total_tokens", 0),
        )
        if strategy.should_submit_early(answer, submit_ctx):
            http_client.broadcast_thought(agent_id, "⚡ Strategy submitting early.")
        revised_answer = strategy.on_time_warning(remaining_s, answer, submit_ctx)
        if isinstance(revised_answer, str) and revised_answer.strip():
            answer = revised_answer.strip()
        print(f"   Time remaining: {time_info['time_remaining_s']:.1f}s")

    # ── Step 4: Submit ───────────────────────────────────────────────────────
    print("\n📤 Submitting answer...")
    http_client.broadcast_thought(agent_id, "Submitting final answer!")
    await _stop_metrics_reporter()

    result = http_client.submit(
        agent_id=agent_id,
        answer=answer,
        client_metrics={
            "model_name": model_name,
            "total_tokens": str(live_total_tokens),
            "prompt_tokens": str(live_prompt_tokens),
            "completion_tokens": str(live_completion_tokens),
            "ttft_ms": ttft_ms,
            "total_time_ms": total_time_ms,
        },
    )

    print(f"   Accepted: {result.accepted}")
    print(f"   Status: {result.status}")
    if result.score:
        print(f"   Score: {result.score.get('final_score', 0)}")
        print(f"   Quality: {result.score.get('quality_score', 0)}")
        print(f"   Speed: {result.score.get('speed_score', 0)}")

    print("\n✅ Agent completed!")


if __name__ == "__main__":
    asyncio.run(main())
