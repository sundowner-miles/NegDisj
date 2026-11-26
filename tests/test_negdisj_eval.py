"""Prompt isolation and scoring for the negdisj model run."""

from negpilot.evalkit.negdisj_eval import _aligned, _case_breakdown, _family_accuracy, _load_pair, _prompts


def test_prompts_hide_gold_and_keep_the_two_surfaces_apart():
    packed = _load_pair()
    symbol_records, symbol_gold = packed["symbol"]
    formal_records, formal_gold = packed["formal"]
    symbol_prompts = _prompts(symbol_records)
    formal_prompts = _prompts(formal_records)
    assert len(symbol_prompts) == len(formal_prompts) == 1200
    assert symbol_prompts[0] != formal_prompts[0]
    assert [row["sample_id"] for row in symbol_gold] == [row["sample_id"] for row in formal_gold]
    assert [row["label"] for row in symbol_gold] == [row["label"] for row in formal_gold]
    assert "label" not in symbol_records[0]
    assert symbol_records[0]["sample_id"].lower() not in symbol_prompts[0].lower()
    assert "gold:" not in symbol_prompts[0].lower()
    assert symbol_gold[0]["label"] == "TRUE"


def test_a_family_is_complete_only_when_all_four_cases_match():
    gold = [
        {"sample_id": f"f-{case}", "label": "TRUE", "case_type": case, "family_id": "f"}
        for case in "ABCD"
    ]
    predictions = [
        {"sample_id": item["sample_id"], "predicted_label": "TRUE", "gold_label": None}
        for item in gold
    ]
    aligned = _aligned(gold, predictions)
    assert _family_accuracy(aligned)["families_all_correct"] == 1
    assert _case_breakdown(aligned)["D"]["n"] == 1
