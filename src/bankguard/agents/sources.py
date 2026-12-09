"""Where the graph gets transfers and scores from.

The graph needs only the small interface below, so tests can use an
in-memory source while real runs use the demo bundle and the served model.
"""

from typing import Protocol


class CaseSource(Protocol):
    alert_threshold: float  # score at or above which a transfer raises an alert

    def transfer(self, case_id: int) -> dict: ...

    def score(self, case_id: int) -> float: ...

    def percentile(self, score: float) -> float: ...


class BundleSource:
    """The demo bundle and the served sequence transformer, as a CaseSource.

    Takes an already loaded DemoScorer, so this module itself never imports torch.
    """

    def __init__(self, scorer):
        if round(float(scorer.data["alert_fpr"][0]), 6) != 0.01:
            raise ValueError("the bundle's first alert threshold must be the 1% budget")
        self.scorer = scorer
        self.alert_threshold = float(scorer.data["alert_threshold"][0])

    def transfer(self, case_id):
        return self.scorer.transfers([self.scorer.data["tx"][case_id]])[0]

    def score(self, case_id):
        return float(self.scorer.score(case_id)[0])

    def percentile(self, score):
        return float(self.scorer.percentile([score])[0])