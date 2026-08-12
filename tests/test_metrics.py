"""Tests for prompt_wizard.metrics — pure functions for text comparison."""

import math

import pytest

from prompt_wizard.metrics import (
    cosine_similarity,
    levenshtein,
    levenshtein_ratio,
    rouge_l,
    score_ponderado,
)

# ---------------------------------------------------------------------------
# Levenshtein distance
# ---------------------------------------------------------------------------


class TestLevenshtein:
    """Edit distance (absolute)."""

    def test_identical_strings(self) -> None:
        assert levenshtein("abc", "abc") == 0

    def test_empty_strings(self) -> None:
        assert levenshtein("", "") == 0

    def test_one_empty(self) -> None:
        assert levenshtein("abc", "") == 3
        assert levenshtein("", "abc") == 3

    def test_single_substitution(self) -> None:
        assert levenshtein("cat", "car") == 1

    def test_completely_different(self) -> None:
        assert levenshtein("abc", "xyz") == 3

    def test_insertion(self) -> None:
        assert levenshtein("cat", "cats") == 1

    def test_deletion(self) -> None:
        assert levenshtein("cats", "cat") == 1


# ---------------------------------------------------------------------------
# Levenshtein ratio (normalized)
# ---------------------------------------------------------------------------


class TestLevenshteinRatio:
    """Normalized similarity ratio."""

    def test_identical(self) -> None:
        assert levenshtein_ratio("abc", "abc") == pytest.approx(1.0)

    def test_identical_empty(self) -> None:
        assert levenshtein_ratio("", "") == pytest.approx(1.0)

    def test_completely_different(self) -> None:
        assert levenshtein_ratio("abc", "xyz") == pytest.approx(0.0)

    def test_one_empty(self) -> None:
        assert levenshtein_ratio("abc", "") == pytest.approx(0.0)

    def test_partial_similarity(self) -> None:
        # "cat" vs "car": 1 substitution out of max_length 3 → 1 - 1/3 ≈ 0.667
        ratio = levenshtein_ratio("cat", "car")
        assert ratio == pytest.approx(2.0 / 3.0)

    def test_longer_strings_partial(self) -> None:
        # "kitten" vs "sitting": dist=3, max_len=7 → 1 - 3/7 ≈ 0.571
        ratio = levenshtein_ratio("kitten", "sitting")
        assert ratio == pytest.approx(1.0 - 3.0 / 7.0)

    def test_symmetric(self) -> None:
        """Ratio is symmetric."""
        a = levenshtein_ratio("abc", "abd")
        b = levenshtein_ratio("abd", "abc")
        assert a == pytest.approx(b)


# ---------------------------------------------------------------------------
# ROUGE-L F-measure
# ---------------------------------------------------------------------------


class TestRougeL:
    """ROUGE-L F-measure (F1)."""

    def test_identical(self) -> None:
        assert rouge_l("abc", "abc") == pytest.approx(1.0)

    def test_identical_empty(self) -> None:
        assert rouge_l("", "") == pytest.approx(1.0)

    def test_completely_different(self) -> None:
        score = rouge_l("abc", "xyz")
        assert score == pytest.approx(0.0)

    def test_partial_overlap(self) -> None:
        """'abc' vs 'abd': LCS='ab', len=2/3 → R=2/3, P=2/3, F=2/3."""
        score = rouge_l("abc", "abd")
        assert score == pytest.approx(2.0 / 3.0)

    def test_subset(self) -> None:
        """Reference is longer and contains candidate."""
        # LCS('abcdef', 'cde') = 'cde', len=3
        # R=3/6=0.5, P=3/3=1.0, F=2/(1/0.5+1/1.0)=2/(2+1)=2/3≈0.667
        score = rouge_l("abcdef", "cde")
        assert score == pytest.approx(2.0 / 3.0)

    def test_reference_shorter(self) -> None:
        """Candidate is longer than reference."""
        # LCS('abc', 'abcdef')='abc', len=3
        # R=3/3=1.0, P=3/6=0.5, F=2/(1+2)=2/3≈0.667
        score = rouge_l("abc", "abcdef")
        assert score == pytest.approx(2.0 / 3.0)

    def test_no_overlap(self) -> None:
        assert rouge_l("abc", "def") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    """Cosine similarity between numeric vectors."""

    def test_identical_vectors(self) -> None:
        v = [1.0, 2.0, 3.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_same_direction(self) -> None:
        sim = cosine_similarity([1.0, 2.0], [2.0, 4.0])
        assert sim == pytest.approx(1.0)

    def test_partial(self) -> None:
        sim = cosine_similarity([1.0, 0.0], [1.0, 1.0])
        # 1/(1*sqrt(2)) = 1/~1.414 = ~0.707
        assert sim == pytest.approx(1.0 / math.sqrt(2.0))

    def test_zero_vector(self) -> None:
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)
        assert cosine_similarity([1.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)

    def test_dimension_mismatch(self) -> None:
        with pytest.raises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_symmetric(self) -> None:
        a = cosine_similarity([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        b = cosine_similarity([4.0, 5.0, 6.0], [1.0, 2.0, 3.0])
        assert a == pytest.approx(b)


# ---------------------------------------------------------------------------
# Score ponderado
# ---------------------------------------------------------------------------


class TestScorePonderado:
    """Weighted composite score."""

    def test_default_weights(self) -> None:
        """Default weights: levenshtein=0.3, cosine=0.3, rouge_l=0.4."""
        score = score_ponderado(
            levenshtein=1.0,
            cosine=1.0,
            rouge_l=1.0,
        )
        assert score == pytest.approx(100.0)

    def test_mid_range(self) -> None:
        score = score_ponderado(
            levenshtein=0.5,
            cosine=0.5,
            rouge_l=0.5,
        )
        assert score == pytest.approx(50.0)

    def test_zero_all(self) -> None:
        score = score_ponderado(
            levenshtein=0.0,
            cosine=0.0,
            rouge_l=0.0,
        )
        assert score == pytest.approx(0.0)

    def test_custom_weights(self) -> None:
        """Custom weights produce different result."""
        score = score_ponderado(
            levenshtein=1.0,
            cosine=0.0,
            rouge_l=0.0,
            w_levenshtein=1.0,
            w_cosine=0.0,
            w_rouge_l=0.0,
        )
        assert score == pytest.approx(100.0)

    def test_weights_must_sum_to_1(self) -> None:
        with pytest.raises(ValueError):
            score_ponderado(0.5, 0.5, 0.5, w_levenshtein=1.0, w_cosine=1.0, w_rouge_l=0.0)

    def test_output_clamped(self) -> None:
        """Score is clamped to 0-100."""
        score = score_ponderado(2.0, 0.0, 0.0, w_levenshtein=1.0, w_cosine=0.0, w_rouge_l=0.0)
        assert score == pytest.approx(100.0)
        score = score_ponderado(-1.0, 0.0, 0.0, w_levenshtein=1.0, w_cosine=0.0, w_rouge_l=0.0)
        assert score == pytest.approx(0.0)