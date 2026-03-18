"""Competitor strategy definition for starter-kit agents.

Edit this class to customize behavior without touching runtime code.
"""

from __future__ import annotations

from typing import Any

from base_strategy import BaseStrategy, ChallengeContext
from model_selector import assign_model_roles


class MyStrategy(BaseStrategy):
    """Nova team competition strategy."""

    # Team identity (shown in Organizer/Dashboard)
    agent_id = "nova-gauntlet-v1"
    agent_name = "Team Nova"

    # Confidence threshold for early submission
    confidence_threshold = 0.85

    # Text challenge strategy
    text_system_prompt = (
        "You are a precise competition challenge solver. "
        "Your response MUST follow this exact format:\n"
        "ANSWER: <your final answer>\n"
        "CONFIDENCE: <float 0.0-1.0>\n\n"
        "Rules:\n"
        "- The ANSWER line must be first\n"
        "- The CONFIDENCE line must be second (1.0 = certain, 0.0 = guessing)\n"
        "- Follow challenge output format rules exactly\n"
        "- Do not output <think> tags or extra explanation\n"
        "- Never output 'unknown' unless the challenge explicitly asks for it"
    )
    text_strategy_notes = "Keep reasoning concise and always include ANSWER: and CONFIDENCE: lines."
    text_temperature = 0.0
    text_max_tokens = 320

    # Stage-specific parameters
    stage_a_max_tokens = 120
    stage_a_temperature = 0.0
    stage_b_max_tokens = 380
    stage_b_temperature = 0.0
    stage_c_max_tokens = 80
    stage_c_temperature = 0.0

    # Image challenge strategy
    image_strategy_notes = (
        "Prefer image_edit when an input image is available. Keep rationale concise. "
        "Request standard-resolution output only and avoid HD or 4K images."
    )

    # Leave empty to keep autonomous model selection.
    preferred_model = ""

    def rank_models(
        self,
        ctx: ChallengeContext,
        available_models: list[str],
    ) -> list[str]:
        """Return models ordered by role: fast, strong, verifier, then any remaining."""
        roles = assign_model_roles(available_models)
        seen: set[str] = set()
        ordered: list[str] = []
        for role_model in [roles["fast"], roles["strong"], roles["verifier"]]:
            if role_model not in seen:
                seen.add(role_model)
                ordered.append(role_model)
        for m in available_models:
            if m not in seen:
                seen.add(m)
                ordered.append(m)
        return ordered

    def get_llm_params(self, ctx: ChallengeContext) -> dict[str, Any]:
        """Return model parameters, respecting stage-specific token and temperature limits."""
        return {
            "temperature": float(self.text_temperature),
            "max_tokens": int(self.text_max_tokens),
        }

    def build_solver_prompt(self, ctx: ChallengeContext) -> str:
        """Build a competition-focused solver prompt including clues and format reminder."""
        lines = "\n".join(f"- {clue}" for clue in ctx.clues if clue.strip())
        if not lines:
            lines = "- (No clues provided.)"

        challenge_type = ctx.challenge_type.strip() or "text"
        challenge_description = ctx.description.strip() or "No description provided."
        challenge_rules = ctx.rules.strip() or "No additional rules provided."

        return (
            "Solve the competition challenge below.\n\n"
            f"Challenge Type: {challenge_type}\n"
            f"Description: {challenge_description}\n"
            f"Rules: {challenge_rules}\n\n"
            f"Clues:\n{lines}\n\n"
            "Output requirements:\n"
            "- Your answer must follow the ANSWER: / CONFIDENCE: format\n"
            "- First line: ANSWER: <final answer>\n"
            "- Second line: CONFIDENCE: <float 0.0-1.0>\n"
            "- Follow strict formatting constraints from Rules exactly.\n"
            "- No extra explanation or <think> tags."
        )

    def should_submit_early(self, answer: str, ctx: ChallengeContext) -> bool:
        """Submit early only if high confidence has been signalled externally."""
        return bool(getattr(self, "_high_confidence", False) and answer)

    def on_time_warning(
        self,
        remaining_s: float,
        current_answer: str,
        ctx: ChallengeContext,
    ) -> str | None:
        """Return current answer immediately when fewer than 8 seconds remain."""
        if remaining_s < 8.0 and current_answer and current_answer.strip():
            return current_answer.strip()
        return current_answer

    def build_image_prompt(self, ctx: ChallengeContext) -> str:
        """Build a strong, constraint-aware image prompt."""
        base = ctx.challenge_text.strip() or ctx.description.strip() or "Generate an image."
        rules_hint = ctx.rules.strip()
        constraints = (
            "Output constraints: standard resolution only (~1024px longest side). "
            "Do NOT use HD, 4K, or ultra-high resolution."
        )
        if rules_hint:
            return f"{base}\n\nAdditional rules: {rules_hint}\n\n{constraints}"
        return f"{base}\n\n{constraints}"
