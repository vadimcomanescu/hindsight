"""#5938: what the consolidation prompt gives the model to decide recency.

The model is told the time comparisons instead of making them. The behaviour is graded by the
system evals ``recency-same-day-amendment-arrives-first`` and ``noisy-service-catalogue``.
"""


def test_prompt_times_share_one_format() -> None:
    # A fact's time arrives as a datetime with sub-second offsets, an observation's as an ISO string:
    # the model compares them, so both must read the same (#5938).
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _prompt_time

    fact = datetime(2026, 10, 21, 9, 48, 0, 10000, tzinfo=timezone.utc)
    assert _prompt_time(fact) == "2026-10-21T09:48Z"
    assert _prompt_time("2026-10-21T10:48:00+00:00") == "2026-10-21T10:48Z"
    assert _prompt_time(None) is None


def test_observation_newer_than_every_input_fact_is_marked() -> None:
    # The model is told the comparison instead of making it (#5938). A message's own time can live
    # only in occurred_* when its session started earlier (#2550), so the latest time counts.
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _build_observations_for_llm, _latest_time
    from hindsight_api.engine.response_models import MemoryFact

    amendment = MemoryFact(
        id="new", text="25 free units", fact_type="observation", mentioned_at="2026-10-21T10:48:00+00:00"
    )
    older = MemoryFact(
        id="old", text="no free units", fact_type="observation", mentioned_at="2026-10-21T08:00:00+00:00"
    )
    batch = _latest_time(datetime(2026, 10, 21, 9, 48, tzinfo=timezone.utc), "2026-10-21T00:00:00+00:00")

    marked, unmarked = _build_observations_for_llm([amendment, older], {}, batch)
    assert marked["newer_than_input_facts"] is True
    assert "newer_than_input_facts" not in unmarked
    # A fact stated in an older session but sent later is newer than an observation in between.
    assert _latest_time("2026-07-01T09:00:00+00:00", "2026-07-10T18:30:00+00:00").day == 10


def test_future_deadline_does_not_mark_earlier_observation_newer() -> None:
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _build_observations_for_llm, _stated_time
    from hindsight_api.engine.response_models import MemoryFact

    # Stated Sept 1 about a delivery due Nov 27: occurred_end is in the future,
    # so a Sept 29 update is still stated after the Sept 1 observation (#7343).
    scheduled = MemoryFact(
        id="sched",
        text="Order due Nov 27",
        fact_type="observation",
        mentioned_at="2026-09-01T08:00:00+00:00",
        occurred_start="2026-09-01T08:00:00+00:00",
        occurred_end="2026-11-27T00:00:00+00:00",
    )
    later_statement = MemoryFact(
        id="later",
        text="Stated Nov 20",
        fact_type="observation",
        mentioned_at="2026-11-20T08:00:00+00:00",
    )
    update_fact_time = _stated_time(
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
    )

    built_sched, built_later = _build_observations_for_llm([scheduled, later_statement], {}, update_fact_time)
    assert "newer_than_input_facts" not in built_sched
    assert built_later["newer_than_input_facts"] is True
    # When mentioned_at is absent, occurred_* still serves as fallback.
    assert _stated_time(None, "2026-07-01T09:00:00+00:00", "2026-07-10T18:30:00+00:00").day == 10


def test_sub_second_offset_in_same_minute_does_not_mark_newer() -> None:
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _build_observations_for_llm, _stated_time
    from hindsight_api.engine.response_models import MemoryFact

    # Retain spaces facts from one post 10 ms apart; both render with the same minute.
    obs_same_minute = MemoryFact(
        id="same-min",
        text="Started using a standing desk",
        fact_type="observation",
        mentioned_at="2026-10-21T08:53:00.020000+00:00",
    )
    obs_next_minute = MemoryFact(
        id="next-min",
        text="Switched back to sitting",
        fact_type="observation",
        mentioned_at="2026-10-21T08:54:00.000000+00:00",
    )
    fact_time = _stated_time(datetime(2026, 10, 21, 8, 53, 0, 10000, tzinfo=timezone.utc))

    built_same, built_next = _build_observations_for_llm([obs_same_minute, obs_next_minute], {}, fact_time)
    assert "newer_than_input_facts" not in built_same
    assert built_next["newer_than_input_facts"] is True


async def test_consolidate_batch_prompt_omits_stated_after_for_future_event_and_same_minute() -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from typing import Any

    from hindsight_api.engine.consolidation.consolidator import _consolidate_batch_with_llm
    from hindsight_api.engine.llm_wrapper import LLMCallResult
    from hindsight_api.engine.response_models import MemoryFact

    captured_prompts: list[str] = []

    class _SpyLLM:
        async def call(self, **kwargs: Any) -> Any:
            captured_prompts.append(kwargs["messages"][-1]["content"])
            answer = {"facts": [{"fact_id": "F1", "kind": "lasting", "existing": [], "adds": "no"}]}
            return LLMCallResult(content=kwargs["response_format"].model_validate(answer))

    obs_future = MemoryFact(
        id="obs-future",
        text="Dental checkup scheduled for December 8.",
        fact_type="observation",
        mentioned_at="2026-11-02T00:00:00+00:00",
        occurred_start="2026-12-08T00:00:00+00:00",
        occurred_end="2026-12-08T00:00:00+00:00",
    )
    obs_same_min = MemoryFact(
        id="obs-same-min",
        text="Clinic mix-up noted.",
        fact_type="observation",
        mentioned_at="2026-11-13T00:00:00.020000+00:00",
    )
    fact = {
        "id": "fact-1",
        "text": "Clinic confirmed a date mix-up on the checkup.",
        "mentioned_at": datetime(2026, 11, 13, 0, 0, 0, 10000, tzinfo=timezone.utc),
        "occurred_start": datetime(2026, 11, 13, 0, 0, tzinfo=timezone.utc),
        "occurred_end": datetime(2026, 11, 13, 0, 0, tzinfo=timezone.utc),
    }
    config = SimpleNamespace(
        llm_output_language=None,
        observations_mission=None,
        consolidation_max_attempts=1,
        consolidation_llm_max_retries=None,
        llm_temperature_consolidation=0.0,
        llm_strict_schema_consolidation=False,
        consolidation_max_completion_tokens=None,
    )

    await _consolidate_batch_with_llm(
        _SpyLLM(),
        [fact],
        [obs_future, obs_same_min],
        {},
        config,
        closest={"fact-1": ["obs-future", "obs-same-min"]},
    )
    assert len(captured_prompts) == 1
    assert "(stated after this fact)" not in captured_prompts[0]
    assert "newer_than_input_facts" not in captured_prompts[0]
