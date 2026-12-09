"""The investigation graph.

This first version is the part that needs no LLM: load the transfer, score
it, and decide whether it closes or goes to investigation. Investigation is
a placeholder node until the investigation agent exists.
"""

import hashlib

from langgraph.graph import END, START, StateGraph

from bankguard.agents.sources import CaseSource
from bankguard.agents.state import CaseState


def in_qa_sample(case_id: int, rate: float, seed: int = 0) -> bool:
    """Whether an unflagged transfer falls in the QA sample.

    Uses a hash of the case id instead of a random draw, so the same cases
    are sampled on every run and results can be reproduced.
    """
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def build_graph(source: CaseSource, qa_rate: float = 0.01, seed: int = 0, checkpointer=None):
    """Compile the graph for one source of cases."""

    def ingest(state: CaseState) -> CaseState:
        return {"transfer": source.transfer(state["case_id"])}

    def score(state: CaseState) -> CaseState:
        s = source.score(state["case_id"])
        return {
            "score": s,
            "percentile": source.percentile(s),
            "flagged": s >= source.alert_threshold,
        }

    def triage(state: CaseState) -> CaseState:
        if state["flagged"]:
            return {"route": "investigate", "route_reason": "alert"}
        if in_qa_sample(state["case_id"], qa_rate, seed):
            return {"route": "investigate", "route_reason": "qa_sample"}
        return {"route": "close", "route_reason": "below_threshold"}

    def close(state: CaseState) -> CaseState:
        return {"status": "closed"}

    def investigate(state: CaseState) -> CaseState:
        # Placeholder: the investigation agent replaces this node in a later step.
        return {"status": "awaiting_investigation"}

    builder = StateGraph(CaseState)
    builder.add_node("ingest", ingest)
    builder.add_node("score", score)
    builder.add_node("triage", triage)
    builder.add_node("close", close)
    builder.add_node("investigate", investigate)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "score")
    builder.add_edge("score", "triage")
    builder.add_conditional_edges("triage", lambda state: state["route"], ["investigate", "close"])
    builder.add_edge("close", END)
    builder.add_edge("investigate", END)
    return builder.compile(checkpointer=checkpointer)