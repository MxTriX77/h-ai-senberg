"""Room for the conversation (agent-loop "Room for the conversation", "Context budget"; app-config "Conversation room
settings"; eval-runner "History in the item log"): the switch and its two backend values, the safe count, the
reserve by tools, the head as measured, the retry on a refusal for length and the history item."""

import re

import pytest

from evals import layers
from haisenberg.config import PROFILE_ENV, ConfigError, load_config
from haisenberg.llm import PER_MESSAGE, estimate_tokens, safe_prefix, safe_tokens
from test_config import base, write, write_profile
from test_router import no_env  # noqa: F401 (a fixture)

LLAMA_TOO_LONG = "the request exceeds the available context size, try increasing it"  # llama-server's wording
OPENAI_TOO_LONG = "This model's maximum context length is 8192 tokens. However, your messages resulted in 9000 tokens."


# --- the config --------------------------------------------------------------------------------------


def test_shipped_values(tmp_path, no_env, monkeypatch):
    cfg = load_config(write(tmp_path))
    mb = cfg.model_backend
    assert cfg.reasoning_policy.keep_conversation is False
    assert mb.usage_request == {"stream_options": {"include_usage": True}}
    too_long = re.compile(mb.too_long_error)
    assert too_long.search(LLAMA_TOO_LONG) and too_long.search(OPENAI_TOO_LONG)
    assert too_long.search("Input is too long for this model") and too_long.search("exceeds the context window")
    assert not too_long.search("Invalid tool call") and not too_long.search("bad")
    row = next(line.split() for line in layers.table(cfg).splitlines() if line.startswith("keep_conversation "))
    assert row[1:3] == ["off", "reasoning_policy.keep_conversation"]
    monkeypatch.setenv("KEEP_CONVERSATION", "true")
    on = load_config(write(tmp_path))
    assert on.reasoning_policy.keep_conversation is True and layers.switches(on)["keep_conversation"]
    assert layers.apply_arm(cfg, layers.BARE, plus=["keep_conversation"])[0] == "bare-plus-keep_conversation"


@pytest.mark.parametrize("value", ["(", "  "])
def test_a_bad_expression(tmp_path, no_env, value):
    data = base()
    data["model_backend"]["too_long_error"] = value
    with pytest.raises(ConfigError, match=r"model_backend\.too_long_error"):
        load_config(write(tmp_path, data))


def test_a_profile_sets_the_values(tmp_path, no_env, monkeypatch):
    path = write(tmp_path)
    write_profile(tmp_path, "other", {"model_backend": {"usage_request": {}, "too_long_error": "prompt is too big"},
                                      "reasoning_policy": {"keep_conversation": True}})
    monkeypatch.setenv(PROFILE_ENV, "other")
    cfg = load_config(path)
    assert cfg.model_backend.usage_request == {}  # an empty mapping replaces the shipped one
    assert cfg.model_backend.too_long_error == "prompt is too big" and cfg.reasoning_policy.keep_conversation is True
    write_profile(tmp_path, "other", {"model_backend": {"usage_request": {"usage": True}}})
    assert load_config(path).model_backend.usage_request == {"stream_options": {"include_usage": True}, "usage": True}


# --- the safe count ----------------------------------------------------------------------------------


def one(text, role="user"):
    return [{"role": role, "content": text}]


def test_letters_and_spaces_count_as_today():
    for text in ("Hello world", "Why does that happen", "Привет мир", "Ἀθῆναι καὶ Σπάρτη", "Straße\tÉcole\n"):
        assert safe_tokens(one(text), 2.0) == estimate_tokens(one(text), 2.0), text
    assert safe_tokens(one("Hello world"), 2.0) == 6 + PER_MESSAGE  # 11 characters at 2.0


def test_digits_count_as_tokens():
    assert safe_tokens(one("7" * 3000, "assistant"), 2.0) == 3000 + PER_MESSAGE
    assert estimate_tokens(one("7" * 3000, "assistant"), 2.0) == 1500 + PER_MESSAGE


def test_mixed_text():
    # M a s s g m o l and two spaces at 2.0 = 5; the 9 digits and marks one each
    assert safe_tokens(one("Mass: 194.19 g/mol."), 2.0) == 5 + 9 + PER_MESSAGE
    # H O C K and four spaces (one of them narrow) at 2.0 = 4; subscript, ×, 1, 0, superscript, ° one each
    assert safe_tokens(one("H₂O × 10³ °C K"), 2.0) == 4 + 6 + PER_MESSAGE
    assert safe_tokens(one("ab", "user") + one("12", "assistant"), 2.0) == 1 + 2 + 2 * PER_MESSAGE


def test_an_uncased_script_counts_each_letter():
    assert safe_tokens(one("水是由氢和氧组成"), 2.0) == 8 + PER_MESSAGE  # Chinese: 8 letters without case
    assert safe_tokens(one("مرحبا بالعالم"), 2.0) == 12 + 1 + PER_MESSAGE  # Arabic: 12 letters; the space at 2.0


def test_tool_calls_tool_json_and_content_parts():
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": '{"expressions": ["2*3"]}'}}]}
    # calculate: 9 letters; the arguments: e x p r e s s i o n s and one space = 12 at 2.0, 12 other characters
    assert safe_tokens([call], 2.0) == 5 + 6 + 12 + PER_MESSAGE
    assert safe_tokens([], 2.0, [{"a": "b c"}]) == 3 + 9  # [{"a": "b c"}]: a, b, c and two spaces; 9 marks
    parts = [{"role": "user", "content": [{"type": "text", "text": "ab 12"}, {"type": "image_url"}]}]
    assert safe_tokens(parts, 2.0) == 2 + 2 + PER_MESSAGE
    assert safe_tokens([{"role": "user", "content": ""}], 2.0) == PER_MESSAGE and safe_tokens([], 2.0) == 0


def test_the_longest_start_that_fits():
    assert safe_prefix("ab" * 10, 5, 2.0) == "ab" * 5  # ten letters are 5 tokens, eleven are 6
    assert safe_prefix("12345", 3, 2.0) == "123" and safe_prefix("x", 0, 2.0) == "" and safe_prefix("x", -4, 2.0) == ""
    text = "Kc = 4.2 × 10⁻³ mol·L⁻¹ at 298 K; ΔH° = −92.4 kJ/mol.\n" * 40  # dense like the model's science answers
    assert safe_prefix(text, 10**6, 2.0) is text
    for tokens in (1, 17, 250, 999):
        start = safe_prefix(text, tokens, 2.0)
        assert safe_tokens(one(start), 2.0) - PER_MESSAGE <= tokens < safe_tokens(one(text[:len(start) + 1]), 2.0) - PER_MESSAGE
    assert len(safe_prefix(text, 999, 2.0)) < 2 * 999  # today's cut (tokens x chars_per_token characters) keeps more
