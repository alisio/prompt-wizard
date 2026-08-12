"""Parsers for Prompt Wizard — prompt/reviewer output extraction and CSV I/O.

Functions:
    parse_implementer_output: Extract prompt from implementer output.
    parse_reviewer_output: Extract score and feedback from reviewer output.
    read_expected_csv: Read CSV file with input/expected columns.
    export_csv: Export rows to CSV string.
    export_json: Export rows to JSON string.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Implementer output parser
# ---------------------------------------------------------------------------


def parse_implementer_output(raw: str) -> dict[str, str]:
    """Extract the prompt from the implementer's raw output.

    If *raw* is valid JSON containing a ``"prompt"`` key, its value
    is returned.  Otherwise the entire *raw* text is used as the
    prompt.

    Args:
        raw: Raw output from the implementer agent.

    Returns:
        A dict with key ``"prompt"``.
    """
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and "prompt" in data:
            return {"prompt": str(data["prompt"])}
    except (json.JSONDecodeError, TypeError):
        pass

    return {"prompt": raw}


# ---------------------------------------------------------------------------
# Reviewer output parser
# ---------------------------------------------------------------------------


def parse_reviewer_output(raw: str) -> dict[str, Any]:
    """Extract score and feedback from the reviewer's raw output.

    If *raw* is valid JSON containing ``"score"`` and/or
    ``"feedback"`` keys, those are extracted.  Missing keys default
    to ``0`` for score and ``""`` for feedback.

    Non-JSON input returns ``{"score": 0, "feedback": ""}``.

    Args:
        raw: Raw output from the reviewer agent.

    Returns:
        A dict with ``"score"`` (int) and ``"feedback"`` (str).
    """
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            score = int(data.get("score", 0))
            feedback = str(data.get("feedback", ""))
            return {"score": score, "feedback": feedback}
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    return {"score": 0, "feedback": ""}


# ---------------------------------------------------------------------------
# CSV reader (input / expected)
# ---------------------------------------------------------------------------


def read_expected_csv(path: str | Path) -> list[tuple[str, str]]:
    """Read a CSV file with two columns (input, expected).

    The first row is treated as a header and skipped.  At least two
    data columns are required per row.

    Args:
        path: Path to the CSV file.

    Returns:
        List of ``(input, expected)`` tuples.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If a data line has fewer than two columns, with
            the line number in the message.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        # Skip header
        next(reader, None)

        for line_num, row in enumerate(reader, start=2):
            # Skip blank lines
            if not row or all(cell.strip() == "" for cell in row):
                continue

            if len(row) < 2:
                raise ValueError(
                    f"Line {line_num}: expected at least 2 columns, got {len(row)}"
                )

            input_val = row[0].strip()
            expected_val = row[1].strip()
            rows.append((input_val, expected_val))

    return rows


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def export_csv(rows: list[dict[str, Any]]) -> str:
    """Export a list of dict rows as a CSV string.

    The first row's keys define the header.  An empty list returns
    an empty string.

    Cells starting with ``=``, ``+``, ``-``, or ``@`` are prefixed
    with a single quote (``'``) to prevent CSV injection attacks.

    Args:
        rows: List of dicts, each representing a row.

    Returns:
        CSV-formatted string.
    """
    if not rows:
        return ""

    # S5: sanitize cells against CSV injection
    _DANGEROUS_PREFIXES = ("=", "+", "-", "@")

    def _sanitize(value: Any) -> str:
        s = str(value)
        if s and s[0] in _DANGEROUS_PREFIXES:
            return "'" + s
        return s

    sanitized = [
        {k: _sanitize(v) for k, v in row.items()}
        for row in rows
    ]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(sanitized[0].keys()))
    writer.writeheader()
    writer.writerows(sanitized)
    return output.getvalue()


def export_json(rows: list[dict[str, Any]]) -> str:
    """Export a list of dict rows as a JSON string.

    Args:
        rows: List of dicts, each representing a row.

    Returns:
        JSON-formatted string.
    """
    return json.dumps(rows, ensure_ascii=False, indent=2)