import asyncio

from ai_provider import AIProviderError
from engine.base import BaseEngine
from engine.fallbacks import procedural_fallback


class ScriptedProvider:
    """Fake provider returning scripted answers, then failing."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    async def generate_response(self, prompt, context="", is_content_generation=False, model_name=None):
        self.prompts.append(prompt)
        if self.answers:
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        raise AIProviderError("server down")


def generate(provider, prompt, **kwargs):
    engine = BaseEngine(provider)
    return asyncio.run(engine._generate_and_validate(prompt, "tiny-model", **kwargs))


def test_broken_json_is_repaired_without_retry():
    provider = ScriptedProvider(["{'name': 'Bree', 'open': True,}"])
    assert generate(provider, "JSON with: name") == {"name": "Bree", "open": True}
    assert len(provider.prompts) == 1


def test_retry_carries_the_error_back_to_the_model():
    provider = ScriptedProvider(["no json at all", '{"name": "Bree"}'])
    assert generate(provider, "JSON with: name") == {"name": "Bree"}
    assert len(provider.prompts) == 2
    assert "could not be used" in provider.prompts[1]
    assert "ONLY the corrected JSON" in provider.prompts[1]


def test_missing_keys_trigger_feedback_retry():
    provider = ScriptedProvider(['{"name": "Bree"}', '{"name": "Bree", "description": "A town."}'])
    result = generate(provider, "prompt", expected_keys=["name", "description"])
    assert result["description"] == "A town."
    assert "missing required keys: description" in provider.prompts[1]


def test_validator_failure_retries_then_succeeds():
    def validator(data):
        if data.get("value", 0) <= 0:
            raise ValueError("value must be positive")

    provider = ScriptedProvider(['{"value": -1}', '{"value": 5}'])
    assert generate(provider, "prompt", validator=validator) == {"value": 5}


def test_exhausted_retries_fall_back_to_playable_world():
    provider = ScriptedProvider([AIProviderError("down")] * 3)
    prompt = (
        "Generate the high-level details for a new fantasy world. "
        "JSON with keys: name, description, optional_regions"
    )
    result = generate(provider, prompt)
    assert result["name"]
    assert len(result["optional_regions"]) == 3
    assert len(provider.prompts) == 3


def test_partial_model_output_is_kept_and_gaps_filled():
    provider = ScriptedProvider(['{"name": "Custom World"}'] * 3)
    prompt = "Generate the high-level details for a new fantasy world. JSON with keys: name, lore_summary, optional_regions"
    result = generate(provider, prompt, expected_keys=["name", "lore_summary", "optional_regions"])
    assert result["name"] == "Custom World"
    assert result["lore_summary"]
    assert len(result["optional_regions"]) == 3


def test_fallback_shapes_match_engine_callers():
    dungeon = procedural_fallback("Generate a 3-level dungeon called 'Deep'. JSON with key 'levels'")
    assert len(dungeon["levels"]) == 3
    assert dungeon["levels"][-1]["enemy"] is None

    floors = procedural_fallback("Generate the interior of 'Inn' (a tavern). The building has 2 floor(s). JSON with key 'floors'")
    assert len(floors["floors"]) == 2

    quest = procedural_fallback("Generate a quest encounter. JSON with: quest_type, name, reward_gold")
    assert quest["quest_type"] == "fetch" and quest["reward_gold"] > 0

    dm = procedural_fallback("You are the Dungeon Master. Choose ONE action. JSON with: action, description")
    assert dm["action"] in {"noop", "premonition"}

    meal = procedural_fallback("The player is cooking at a campfire. JSON with: name, heal_amount")
    assert meal["heal_amount"] > 0

    # Deterministic: same prompt, same fallback.
    assert procedural_fallback("anything") == procedural_fallback("anything")
