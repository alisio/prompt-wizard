"""Text comparison metrics for Prompt Wizard.

Pure, deterministic functions for computing similarity between
texts and scoring evaluation results.

Functions:
    levenshtein: Edit distance between two strings.
    levenshtein_ratio: Normalized similarity (0.0-1.0).
    rouge_l: ROUGE-L F-measure for reference/candidate pairs.
    cosine_similarity: Cosine similarity between two vectors.
    score_ponderado: Weighted composite score (0-100).
"""

from __future__ import annotations

import math


def levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Minimum number of single-character edits required to
        transform *a* into *b*.
    """
    if len(a) < len(b):
        a, b = b, a

    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(
                min(
                    curr[j] + 1,
                    prev[j + 1] + 1,
                    prev[j] + cost,
                )
            )
        prev = curr

    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    """Compute the normalized Levenshtein similarity ratio.

    Ratio = 1 - (distance / max(len(a), len(b)))
    Two empty strings return 1.0.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Float in [0.0, 1.0] where 1.0 means identical.
    """
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein(a, b) / max_len)


def _lcs_length(a: str, b: str) -> int:
    """Compute the length of the longest common subsequence."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def rouge_l(reference: str, candidate: str) -> float:
    """Compute the ROUGE-L F-measure between two strings.

    ROUGE-L is based on the longest common subsequence (LCS).
    The F-measure is the harmonic mean of precision and recall
    computed from the LCS length.

    Args:
        reference: Reference (expected) string.
        candidate: Candidate (actual) string.

    Returns:
        F-measure in [0.0, 1.0]; 1.0 means perfect match.
    """
    if not reference and not candidate:
        return 1.0

    lcs = _lcs_length(reference, candidate)
    if lcs == 0:
        return 0.0

    ref_len = len(reference)
    cand_len = len(candidate)

    recall = lcs / ref_len if ref_len > 0 else 1.0
    precision = lcs / cand_len if cand_len > 0 else 1.0

    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [0.0, 1.0].

    Raises:
        ValueError: If vectors have different lengths.
    """
    if len(a) != len(b):
        raise ValueError(
            f"Vector dimension mismatch: {len(a)} vs {len(b)}"
        )

    dot = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai * ai for ai in a))
    norm_b = math.sqrt(sum(bi * bi for bi in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


def score_ponderado(
    levenshtein: float,
    cosine: float,
    rouge_l: float,
    w_levenshtein: float = 0.3,
    w_cosine: float = 0.3,
    w_rouge_l: float = 0.4,
) -> float:
    """Compute a weighted composite score from individual metrics.

    Each metric input must be in [0.0, 1.0]. The weighted sum is
    scaled to [0, 100].

    Args:
        levenshtein: Levenshtein ratio (0.0-1.0).
        cosine: Cosine similarity (0.0-1.0).
        rouge_l: ROUGE-L F-measure (0.0-1.0).
        w_levenshtein: Weight for Levenshtein ratio (default 0.3).
        w_cosine: Weight for cosine similarity (default 0.3).
        w_rouge_l: Weight for ROUGE-L (default 0.4).

    Returns:
        Composite score in [0, 100].

    Raises:
        ValueError: If weights do not sum to 1.0.
    """
    total_weight = w_levenshtein + w_cosine + w_rouge_l
    if abs(total_weight - 1.0) > 1e-9:
        raise ValueError(
            f"Weights must sum to 1.0, got {total_weight}"
        )

    weighted = (
        w_levenshtein * levenshtein
        + w_cosine * cosine
        + w_rouge_l * rouge_l
    )
    raw = weighted * 100.0
    return max(0.0, min(100.0, raw))