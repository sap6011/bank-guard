"""The deterministic part of the investigation graph: ingest, score and triage.

Uses an in-memory source, so it runs in CI without the bundle or torch.
"""

import pytest

pytest.importorskip("langgraph")

from bankguard.agents.graph import build_graph, in_qa_sample

SCORES = {1: 0.9, 2: 0.01, 3: 0.08}  # case id -> score, around an alert threshold of 0.08


class FakeSource:
    """Three made-up transfers with fixed scores, around an alert threshold of 0.08."""

    alert_threshold = 0.08

    def transfer(self, case_id):
        return {
            "time": "2022-09-09 10:00", "from_account": f"A{case_id}", "to_account": "B",
            "amount": 100.0, "currency": "US Dollar", "payment_format": "ACH",
        }

    def score(self, case_id):
        return SCORES[case_id]

    def percentile(self, score):
        return round(score * 100, 2)


def run(case_id, qa_rate=0.0):
    return build_graph(FakeSource(), qa_rate=qa_rate).invoke({"case_id": case_id})


def test_flagged_transfer_goes_to_investigation():
    case = run(1)
    assert case["flagged"] and case["route_reason"] == "alert"
    assert case["status"] == "awaiting_investigation"


def test_unflagged_transfer_closes():
    case = run(2)
    assert not case["flagged"] and case["route_reason"] == "below_threshold"
    assert case["status"] == "closed"


def test_score_at_the_threshold_is_flagged():
    assert run(3)["route_reason"] == "alert"


def test_qa_sample_sends_an_unflagged_transfer_to_investigation():
    case = run(2, qa_rate=1.0)
    assert case["route_reason"] == "qa_sample" and case["status"] == "awaiting_investigation"


def test_qa_sample_is_reproducible_and_close_to_its_rate():
    ids = range(100_000)
    sample = [in_qa_sample(i, 0.01) for i in ids]
    assert sample == [in_qa_sample(i, 0.01) for i in ids]
    assert 0.009 < sum(sample) / len(sample) < 0.011
    assert sample != [in_qa_sample(i, 0.01, seed=1) for i in ids]