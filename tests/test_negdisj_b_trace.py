"""The case-B trace sample stays fixed and the prompt hides gold."""

from negpilot.evalkit.negdisj_b_trace import (
    configure_variant,
    llama_request,
    parse_trace_answer,
    prompt_record,
    render_trace,
    sample_b_errors,
)


def test_thirty_case_b_errors_are_stable_and_were_missed_by_every_model():
    first = sample_b_errors(30, 20261121)
    second = sample_b_errors(30, 20261121)
    assert [item["sample_id"] for item in first] == [item["sample_id"] for item in second]
    assert len(first) == 30
    assert {item["case_type"] for item in first} == {"B"}
    assert {item["gold_label"] for item in first} == {"UNKNOWN"}
    for item in first:
        assert set(item["original_predictions"]) == {
            "qwen35-4b-symbol",
            "qwen35-4b-formal",
            "qwen35-9b-symbol",
            "qwen35-9b-formal",
            "qwen38-27b-symbol",
            "qwen38-27b-formal",
        }
        assert "UNKNOWN" not in item["original_predictions"].values()


def test_trace_prompt_asks_for_reasoning_without_the_gold_fields():
    configure_variant("reasoning-first")
    item = sample_b_errors(1, 20261121)[0]
    prompt = render_trace(prompt_record(item, "formal"))
    assert "Reasoning:" in prompt
    assert "Answer: [TRUE / FALSE / UNKNOWN]" in prompt
    assert prompt.index("Reasoning:") < prompt.index("Answer:")
    assert item["surfaces"]["formal"]["knowledge_base"][0] in prompt
    assert item["sample_id"].lower() not in prompt.lower()
    assert "gold_label" not in prompt.lower()
    assert "proof_trace" not in prompt.lower()
    symbol = render_trace(prompt_record(item, "symbol"))
    assert symbol != prompt


def test_answer_first_prompt_puts_the_label_before_reasoning():
    configure_variant("answer-first")
    item = sample_b_errors(1, 20261121)[0]
    prompt = render_trace(prompt_record(item, "formal"))
    assert prompt.index("Answer:") < prompt.index("Reasoning:")
    assert "First, provide your answer." in prompt
    assert item["sample_id"].lower() not in prompt.lower()
    configure_variant("reasoning-first")


def test_answer_parser_and_token_limit_are_explicit():
    assert parse_trace_answer("Reasoning: the disjunct is already true.\n\nAnswer: UNKNOWN") == "UNKNOWN"
    assert parse_trace_answer("Answer: TRUE\n\nReasoning: later says UNKNOWN") == "TRUE"
    assert parse_trace_answer("no label here") == "invalid_output"
    assert llama_request("prompt", 1024)["max_tokens"] == 1024
    assert llama_request("prompt", 1024)["chat_template_kwargs"] == {"enable_thinking": False}
