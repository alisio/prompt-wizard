"""Tests for prompt_wizard.parsers — prompt/reviewer extraction, CSV I/O."""

import json
from pathlib import Path

import pytest

from prompt_wizard.parsers import (
    export_csv,
    export_json,
    parse_implementer_output,
    parse_reviewer_output,
    read_expected_csv,
)

# ---------------------------------------------------------------------------
# parse_implementer_output
# ---------------------------------------------------------------------------


class TestParseImplementerOutput:
    """Extract prompt from implementer output."""

    def test_valid_json(self) -> None:
        """Valid JSON with prompt key returns the prompt value."""
        raw = '{"prompt": "You are a helpful assistant."}'
        result = parse_implementer_output(raw)
        assert result["prompt"] == "You are a helpful assistant."

    def test_valid_json_with_extra_fields(self) -> None:
        """Extra fields in JSON are ignored."""
        raw = '{"prompt": "Be concise.", "extra": "ignored"}'
        result = parse_implementer_output(raw)
        assert result["prompt"] == "Be concise."

    def test_non_json_fallback(self) -> None:
        """Non-JSON text is used as the prompt directly."""
        result = parse_implementer_output("Just a plain text prompt.")
        assert result["prompt"] == "Just a plain text prompt."

    def test_json_without_prompt_key(self) -> None:
        """JSON without 'prompt' key falls back to using the raw text."""
        raw = '{"something": "else"}'
        result = parse_implementer_output(raw)
        assert result["prompt"] == raw


# ---------------------------------------------------------------------------
# parse_reviewer_output
# ---------------------------------------------------------------------------


class TestParseReviewerOutput:
    """Extract score and feedback from reviewer output."""

    def test_valid_json(self) -> None:
        raw = '{"score": 85, "feedback": "Good prompt."}'
        result = parse_reviewer_output(raw)
        assert result["score"] == 85
        assert result["feedback"] == "Good prompt."

    def test_valid_json_with_extra_fields(self) -> None:
        raw = '{"score": 90, "feedback": "Great!", "extra": "ignored"}'
        result = parse_reviewer_output(raw)
        assert result["score"] == 90
        assert result["feedback"] == "Great!"

    def test_non_json_fallback(self) -> None:
        """Non-JSON returns score=0, feedback=''."""
        result = parse_reviewer_output("Some text")
        assert result["score"] == 0
        assert result["feedback"] == ""

    def test_json_without_score_key(self) -> None:
        """JSON without 'score' key: score defaults to 0."""
        raw = '{"feedback": "ok"}'
        result = parse_reviewer_output(raw)
        assert result["score"] == 0
        assert result["feedback"] == "ok"

    def test_json_without_feedback_key(self) -> None:
        """JSON without 'feedback' key: feedback defaults to ''."""
        raw = '{"score": 75}'
        result = parse_reviewer_output(raw)
        assert result["score"] == 75
        assert result["feedback"] == ""


# ---------------------------------------------------------------------------
# read_expected_csv
# ---------------------------------------------------------------------------


class TestReadExpectedCSV:
    """Read CSV with input/expected columns."""

    def test_basic_csv(self, tmp_path: Path) -> None:
        path = tmp_path / "test.csv"
        path.write_text("input,expected\nhello,world\nfoo,bar\n")
        rows = read_expected_csv(str(path))
        assert len(rows) == 2
        assert rows[0] == ("hello", "world")
        assert rows[1] == ("foo", "bar")

    def test_with_bom(self, tmp_path: Path) -> None:
        """BOM at start of file is handled."""
        path = tmp_path / "bom.csv"
        path.write_bytes(b"\xef\xbb\xbfinput,expected\na,b\n")
        rows = read_expected_csv(str(path))
        assert len(rows) == 1
        assert rows[0] == ("a", "b")

    def test_with_quotes_and_commas(self, tmp_path: Path) -> None:
        """Values with commas and quotes are properly parsed."""
        path = tmp_path / "quoted.csv"
        path.write_text('input,expected\n"hello, world","foo, bar"\n')
        rows = read_expected_csv(str(path))
        assert rows[0] == ("hello, world", "foo, bar")

    def test_skip_blank_lines(self, tmp_path: Path) -> None:
        """Blank lines are ignored."""
        path = tmp_path / "blanks.csv"
        path.write_text("input,expected\na,b\n\nc,d\n\n")
        rows = read_expected_csv(str(path))
        assert len(rows) == 2
        assert rows[1] == ("c", "d")

    def test_invalid_line_raises(self, tmp_path: Path) -> None:
        """Line with fewer than 2 columns raises ValueError with line number."""
        path = tmp_path / "invalid.csv"
        path.write_text("input,expected\na\nb,c,d\n")
        with pytest.raises(ValueError) as excinfo:
            read_expected_csv(str(path))
        assert "line 2" in str(excinfo.value).lower()

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            read_expected_csv("/nonexistent/path.csv")


# ---------------------------------------------------------------------------
# export_csv
# ---------------------------------------------------------------------------


class TestExportCSV:
    """Export rows to CSV."""

    def test_basic_export(self) -> None:
        rows = [
            {"input": "hi", "expected": "hello", "score": 85.0},
            {"input": "bye", "expected": "goodbye", "score": 90.0},
        ]
        output = export_csv(rows)
        assert "input,expected,score" in output
        assert "hi,hello,85.0" in output or '"hi","hello",85.0' in output
        assert "bye,goodbye,90.0" in output or '"bye","goodbye",90.0' in output

    def test_empty_list(self) -> None:
        assert export_csv([]) == ""


# ---------------------------------------------------------------------------
# export_json
# ---------------------------------------------------------------------------


class TestExportJSON:
    """Export rows to JSON."""

    def test_basic_export(self) -> None:
        rows = [
            {"input": "hi", "expected": "hello"},
            {"input": "bye", "expected": "goodbye"},
        ]
        output = export_json(rows)
        data = json.loads(output)
        assert len(data) == 2
        assert data[0]["input"] == "hi"

    def test_empty_list(self) -> None:
        assert export_json([]) == "[]"


# ---------------------------------------------------------------------------
# S5 — CSV injection sanitization
# ---------------------------------------------------------------------------


class TestCsvInjection:
    """export_csv must sanitize cells starting with =, +, -, @."""

    def test_equals_prefix_is_sanitized(self) -> None:
        """Cell starting with '=' gets a single-quote prefix."""
        rows = [{"value": "=CMD(1)"}]
        result = export_csv(rows)
        assert "'=CMD(1)" in result

    def test_plus_prefix_is_sanitized(self) -> None:
        rows = [{"value": "+1+2"}]
        result = export_csv(rows)
        assert "'+1+2" in result

    def test_minus_prefix_is_sanitized(self) -> None:
        rows = [{"value": "-1"}]
        result = export_csv(rows)
        assert "'-1" in result

    def test_at_prefix_is_sanitized(self) -> None:
        rows = [{"value": "@SUM"}]
        result = export_csv(rows)
        assert "'@SUM" in result

    def test_normal_cells_unchanged(self) -> None:
        """Normal values are not prefixed."""
        rows = [{"name": "Alice", "score": "95"}]
        result = export_csv(rows)
        assert "=Alice" not in result
        assert "Alice" in result