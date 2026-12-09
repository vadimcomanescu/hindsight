"""Verify retain extraction prompts prefer named speakers over a generic "user" entity."""

from dataclasses import replace

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.retain.fact_extraction import _build_extraction_prompt_and_schema


def test_extraction_prompts_prefer_named_speaker_over_generic_user_entity() -> None:
    base = HindsightConfig.from_env()
    for mode in ("concise", "verbose", "custom"):
        cfg = replace(
            base,
            retain_extraction_mode=mode,
            retain_custom_instructions="Extract decisions and commitments." if mode == "custom" else None,
        )
        prompt = _build_extraction_prompt_and_schema(cfg).system_prompt
        assert 'Always include "user" when fact is about the user' not in prompt
        assert 'ALWAYS include "user" when fact is about the user' not in prompt
        assert "use their name rather than a generic label" in prompt
        assert 'include "user" only when the speaker is unnamed' in prompt
