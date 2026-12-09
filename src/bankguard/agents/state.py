"""The case record that flows through the investigation graph."""

from typing import Literal, TypedDict

Route = Literal["investigate", "close"]


class CaseState(TypedDict, total=False):
    """One case: a demo transfer and everything the graph learns about it.

    Nodes fill the fields in order, each returning only the fields it sets.
    Ground-truth labels (laundering or not, typology) are never stored here,
    so no node, and no LLM, can see them; evaluation reads them separately.
    """

    case_id: int  # position of the transfer in the demo bundle
    transfer: dict  # time, accounts, amount, currency and payment format
    score: float  # the sequence transformer's raw score
    percentile: float  # share of validation transfers scoring at or below it
    flagged: bool  # whether the score crosses the 1% alert threshold
    route: Route
    route_reason: Literal["alert", "qa_sample", "below_threshold"]
    status: Literal["closed", "awaiting_investigation"]