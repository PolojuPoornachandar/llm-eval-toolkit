"""Classical n-gram overlap metrics: BLEU and ROUGE-L, implemented from scratch."""
from __future__ import annotations

import math
from collections import Counter

from .base import Metric, MetricOutcome


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


class BleuMetric(Metric):
    """Sentence-level BLEU: n-gram precision (1..max_n) with a brevity penalty."""

    key = "bleu"
    display_name = "BLEU"

    def __init__(self, max_n: int = 4):
        self.max_n = max_n

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        if not reference:
            return MetricOutcome(self.display_name, 0.0, {"reason": "no reference provided"})

        cand = _tokenize(response)
        ref = _tokenize(reference)
        if not cand:
            return MetricOutcome(self.display_name, 0.0, {"reason": "empty response"})

        precisions = []
        for n in range(1, self.max_n + 1):
            cand_ngrams = _ngrams(cand, n)
            if not cand_ngrams:
                # response is shorter than this n-gram order; skip rather than
                # letting a zero precision blow up the geometric mean via log(0)
                continue
            ref_ngrams = _ngrams(ref, n)
            overlap = sum(min(c, ref_ngrams.get(g, 0)) for g, c in cand_ngrams.items())
            total = sum(cand_ngrams.values())
            # +1 smoothing so a single missing n-gram order doesn't zero the score
            precisions.append((overlap + 1) / (total + 1))

        if not precisions:
            return MetricOutcome(
                self.display_name, 0.0, {"reason": "response too short for any n-gram order"}
            )

        geo_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        bp = 1.0 if len(cand) >= len(ref) else math.exp(1 - len(ref) / max(len(cand), 1))
        bleu = bp * geo_mean

        return MetricOutcome(
            self.display_name,
            round(bleu, 4),
            {"precisions": [round(p, 4) for p in precisions], "brevity_penalty": round(bp, 4)},
        )


def _lcs_length(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


class RougeLMetric(Metric):
    """ROUGE-L: F1 over the longest common subsequence of tokens."""

    key = "rouge"
    display_name = "ROUGE-L"

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        if not reference:
            return MetricOutcome(self.display_name, 0.0, {"reason": "no reference provided"})

        cand = _tokenize(response)
        ref = _tokenize(reference)
        if not cand or not ref:
            return MetricOutcome(self.display_name, 0.0, {"reason": "empty text"})

        lcs = _lcs_length(cand, ref)
        precision = lcs / len(cand)
        recall = lcs / len(ref)
        f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

        return MetricOutcome(
            self.display_name,
            round(f1, 4),
            {"precision": round(precision, 4), "recall": round(recall, 4)},
        )
