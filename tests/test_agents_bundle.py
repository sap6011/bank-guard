"""The investigation graph on real demo transfers, with the served model.

Needs the trained model and the demo bundle, which are not in git, so these
tests are skipped in CI and run on the machine that built them.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("langgraph")

from bankguard.agents.graph import build_graph, in_qa_sample
from bankguard.agents.sources import BundleSource
from bankguard.serving import DemoScorer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "sequence"
BUNDLE = ROOT / "models" / "demo" / "bundle.npz"

pytestmark = pytest.mark.skipif(
    not (BUNDLE.exists() and (MODEL_DIR / "preprocessing.json").exists()),
    reason="needs the trained model and the demo bundle",
)


@pytest.fixture(scope="module")
def source():
    return BundleSource(DemoScorer(MODEL_DIR, BUNDLE))


@pytest.fixture(scope="module")
def graph(source):
    return build_graph(source)


@pytest.mark.parametrize(
    "case_id, reason", [(0, "alert"), (209, "below_threshold"), (392, "qa_sample")]
)
def test_known_cases_take_the_expected_route(graph, case_id, reason):
    assert graph.invoke({"case_id": case_id})["route_reason"] == reason


def test_routes_follow_the_served_alerts(graph, source):
    d = source.scorer.data
    for i in np.random.default_rng(0).choice(len(d["tx"]), size=60, replace=False).tolist():
        case = graph.invoke({"case_id": i})
        flagged = bool(d["evaluated_score"][i] >= source.alert_threshold)
        assert case["flagged"] == flagged
        if not flagged:
            expected = "qa_sample" if in_qa_sample(i, 0.01) else "below_threshold"
            assert case["route_reason"] == expected


def test_transfer_facts_hold_no_labels(source):
    keys = {"time", "from_account", "to_account", "amount", "currency", "payment_format"}
    assert set(source.transfer(0)) == keys