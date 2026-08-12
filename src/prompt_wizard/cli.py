"""Typer CLI for Prompt Wizard — ``prompt-wizard`` entry point.

Commands:

- **wizard**: Run the prompt refinement loop and display the best prompt.
- **wizard-eval**: Evaluate a model against a CSV of (input, expected) pairs.
- **wizard-serve**: Start the FastAPI web server.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from prompt_wizard.config import AppConfig, RunOverrides, apply_overrides, load_config
from prompt_wizard.embedder import DeterministicEmbedder
from prompt_wizard.engine.batch import run_evaluation
from prompt_wizard.engine.runner import run_prompt_wizard
from prompt_wizard.llm_client import HttpxLLMClient
from prompt_wizard.models import Evaluation, Run, Snapshot, Status
from prompt_wizard.notifier import Notifier
from prompt_wizard.parsers import read_expected_csv
from prompt_wizard.repository import Repository, SqliteRepository

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="prompt-wizard",
    help="Iterative prompt refinement engine.",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_config_path(config_arg: Path | None) -> Path:
    """Return the config path to use.

    If *config_arg* is provided and exists, return it.
    Otherwise look for ``config.yaml`` in the current directory.
    If that does not exist either, fall back to the bundled example config.
    """
    if config_arg is not None:
        return config_arg

    cwd_cfg = Path.cwd() / "config.yaml"
    if cwd_cfg.exists():
        return cwd_cfg

    # Bundled example config
    return Path(__file__).parent / "config.example.yaml"


def _make_llm_client(model: str | None = None) -> HttpxLLMClient:
    """Build an ``HttpxLLMClient`` from environment variables.

    Reads ``OPENAI_BASE_URL`` and ``OPENAI_API_KEY``.
    ``OPENAI_BASE_URL`` defaults to ``https://api.openai.com/v1``; the
    trailing ``/v1`` is stripped if present so the client does not double it.
    """
    import os

    base_url = os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1",
    ).rstrip("/")
    # Strip trailing /v1 so the client does not produce /v1/v1/chat/completions
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")

    api_key = os.environ.get("OPENAI_API_KEY", "")

    return HttpxLLMClient(
        base_url=base_url,
        api_key=api_key,
        model=model or "gpt-4o",
    )


def _build_repo(db_path: Path | None) -> SqliteRepository:
    """Build a ``SqliteRepository``.

    Uses ``sqlite:///{db_path}`` if *db_path* is provided, otherwise
    ``sqlite:///prompt_wizard.db`` in the current directory.
    """
    if db_path is not None:
        url = f"sqlite:///{db_path}"
    else:
        url = "sqlite:///prompt_wizard.db"
    return SqliteRepository(url=url)


def _save_snapshot(
    repo: Repository,
    run_id: int,
    snapshot_cfg: AppConfig,
) -> None:
    """Persist a configuration snapshot for a run."""
    snap_config = json.dumps({
        "target_score": snapshot_cfg.run_defaults.target_score,
        "max_iterations": snapshot_cfg.run_defaults.max_iterations,
        "max_failed_iterations": snapshot_cfg.run_defaults.max_failed_iterations,
        "tie_break": snapshot_cfg.run_defaults.tie_break,
        "reviewer_samples": snapshot_cfg.reviewer.samples,
        "reviewer_temperature": snapshot_cfg.reviewer.temperature,
        "implementer_max_retries": snapshot_cfg.implementer.max_retries,
        "provider_max_retries": snapshot_cfg.provider.max_retries,
    })
    repo.save_snapshot(Snapshot(run_id=run_id, config=snap_config))


def _show_run_summary(repo: Repository, run_id: int) -> None:
    """Print a summary of a completed/failed run."""
    run = repo.get_run(run_id)
    if run is None:
        return

    if run.status == Status.FAILED:
        typer.secho(f"Run #{run_id} FAILED.", fg=typer.colors.RED, bold=True)
        sys.exit(1)

    sys.stdout.write("\n")
    typer.secho(
        f"Run #{run_id} completed — best score: {run.best_score:.1f}",
        fg=typer.colors.GREEN, bold=True,
    )
    if run.best_prompt:
        sys.stdout.write("\nBest prompt:\n")
        sys.stdout.write("─" * 60 + "\n")
        sys.stdout.write(run.best_prompt + "\n")
        sys.stdout.write("─" * 60 + "\n")

    # Show iteration summary
    iters = repo.list_iterations(run_id)
    if iters:
        sys.stdout.write("\nIterations:\n")
        for it in iters:
            score_str = f"{it.score:.1f}" if it.score is not None else "N/A"
            prompt_preview = (it.prompt or "")[:60].replace("\n", " ")
            sys.stdout.write(f"  #{it.number} | score: {score_str} | {prompt_preview}\n")


# ---------------------------------------------------------------------------
# Callable notifier for --poll
# ---------------------------------------------------------------------------


class _PollNotifier:
    """Prints each iteration's score to stderr as it completes."""

    def notify(
        self,
        run_id: int,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if event == "iteration_completed":
            sys.stderr.write(".")
            sys.stderr.flush()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def wizard(
    desired_output: Annotated[str, typer.Option("--desired-output", "-d",
        help="Description of the desired output.")],
    context_input: Annotated[str | None, typer.Option("--context-input", "-c",
        help="Optional user / context description.")] = None,
    target_score: Annotated[int | None, typer.Option("--target-score", "-s",
        help="Score target (0–100) that stops iteration.")] = None,
    max_iterations: Annotated[int | None, typer.Option("--max-iterations", "-i",
        help="Maximum number of refinement iterations.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-f",
        help="Path to configuration file.",
        exists=False)] = None,
    model: Annotated[str | None, typer.Option("--model", "-m",
        help="Override the LLM model for implementer / reviewer.")] = None,
    profile: Annotated[str | None, typer.Option("--profile", "-p",
        help="Target model profile for the run.")] = None,
    db: Annotated[Path | None, typer.Option("--db",
        help="Path to SQLite database file.",
        exists=False)] = None,
    poll: Annotated[bool, typer.Option("--poll",
        help="Show progress indicator during execution.")] = False,
) -> None:
    """Generate an optimized prompt through iterative refinement.

    Creates a run, executes the implementer→reviewer loop, and displays
    the best prompt found.
    """
    cfg = load_config(_resolve_config_path(config))
    repo = _build_repo(db)
    llm = _make_llm_client(model)

    # Resolve target profile
    target_profile = profile or "gpt-4o"

    # Build overrides
    overrides = RunOverrides(
        target_score=target_score,
        max_iterations=max_iterations,
    )
    snapshot_cfg = apply_overrides(cfg, overrides)

    # Create Run
    run = Run(
        desired_output=desired_output,
        context_input=context_input or None,
        target_profile=target_profile,
        target_score=snapshot_cfg.run_defaults.target_score,
        max_iterations=snapshot_cfg.run_defaults.max_iterations,
    )
    saved = repo.add_run(run)
    if saved.id is None:  # pragma: no cover
        logger.error("Repository did not assign an ID to the new run")
        typer.secho("Error: failed to create run.", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
    run_id = saved.id

    # Save snapshot
    _save_snapshot(repo, run_id, snapshot_cfg)

    typer.echo(f"Run #{run_id} created.")

    # Run the engine
    notifier: Notifier | None = _PollNotifier() if poll else None
    try:
        run_prompt_wizard(
            run_id=run_id,
            config=snapshot_cfg,
            repo=repo,
            llm=llm,
            notifier=notifier,
        )
    except Exception:
        logger.exception("Prompt wizard run #%d failed unexpectedly", run_id)
        typer.secho(
            "An unexpected error occurred during prompt wizard execution. "
            "See logs for details.",
            fg=typer.colors.RED, bold=True,
        )
        raise typer.Exit(code=1)

    # Show summary
    _show_run_summary(repo, run_id)


@app.command()
def wizard_eval(
    csv: Annotated[Path, typer.Option("--csv",
        help="Path to CSV file with input,expected columns.",
        exists=False)],
    message_template: Annotated[str | None, typer.Option("--message-template", "-t",
        help="Message template (use {input} as placeholder).")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-f",
        help="Path to configuration file.",
        exists=False)] = None,
    model: Annotated[str | None, typer.Option("--model", "-m",
        help="Override the LLM model.")] = None,
    db: Annotated[Path | None, typer.Option("--db",
        help="Path to SQLite database file.",
        exists=False)] = None,
) -> None:
    """Evaluate a model against a CSV of (input, expected) pairs.

    Reads the CSV, sends each input to the LLM, computes similarity
    metrics, and displays aggregate scores.
    """
    # Validate CSV exists early
    csv_path = Path(csv)
    if not csv_path.exists():
        typer.secho(
            f"Error: CSV file not found: {csv_path}",
            fg=typer.colors.RED, bold=True,
            err=True,
        )
        raise typer.Exit(code=1)

    # Read CSV to validate format early
    try:
        rows_data = read_expected_csv(str(csv_path))
    except Exception as exc:
        typer.secho(
            f"Error reading CSV: {exc}",
            fg=typer.colors.RED, bold=True,
            err=True,
        )
        raise typer.Exit(code=1) from exc

    cfg = load_config(_resolve_config_path(config))
    repo = _build_repo(db)
    llm = _make_llm_client(model)
    embedder = DeterministicEmbedder()

    # Create Evaluation
    ev = Evaluation(
        csv_path=str(csv_path),
        target_profile=model or "gpt-4o",
        message_template=message_template or "{input}",
        total_rows=len(rows_data),
    )
    saved = repo.add_evaluation(ev)
    if saved.id is None:  # pragma: no cover
        logger.error("Repository did not assign an ID to the new evaluation")
        typer.secho("Error: failed to create evaluation.", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
    evaluation_id = saved.id

    typer.echo(f"Evaluation #{evaluation_id} created ({len(rows_data)} rows).")

    # Run evaluation
    try:
        run_evaluation(
            evaluation_id=evaluation_id,
            config=cfg,
            repo=repo,
            llm=llm,
            embedder=embedder,
        )
    except Exception:
        logger.exception("Evaluation #%d failed unexpectedly", evaluation_id)
        typer.secho(
            "An unexpected error occurred during evaluation. "
            "See logs for details.",
            fg=typer.colors.RED, bold=True,
        )
        raise typer.Exit(code=1)

    # Display results
    evaluation = repo.get_evaluation(evaluation_id)
    if evaluation is None:
        typer.secho("Error: evaluation not found after run.", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    if evaluation.status == Status.FAILED:
        typer.secho(
            f"Evaluation #{evaluation_id} FAILED.",
            fg=typer.colors.RED, bold=True,
        )
        raise typer.Exit(code=1)

    sys.stdout.write("\nResults per row:\n")
    rows = repo.list_rows(evaluation_id)
    for row in rows:
        response_preview = (row.response or "")[:60].replace("\n", " ")
        score_str = f"{row.score:.1f}" if row.score is not None else "N/A"
        sys.stdout.write(
            f"  #{row.row_number} | input: {row.input[:40]:40s} | "
            f"response: {response_preview:40s} | score: {score_str}\n"
        )

    sys.stdout.write("\nAggregates:\n")
    sys.stdout.write(f"  Total rows:  {evaluation.total_rows}\n")
    avg = f"{evaluation.avg_score:.2f}" if evaluation.avg_score is not None else "N/A"
    p50 = f"{evaluation.p50_score:.2f}" if evaluation.p50_score is not None else "N/A"
    p90 = f"{evaluation.p90_score:.2f}" if evaluation.p90_score is not None else "N/A"
    sys.stdout.write(f"  Avg score:   {avg}\n")
    sys.stdout.write(f"  P50 score:   {p50}\n")
    sys.stdout.write(f"  P90 score:   {p90}\n")


@app.command()
def wizard_serve(
    host: Annotated[str, typer.Option("--host", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
    config: Annotated[Path | None, typer.Option("--config", "-f",
        help="Path to configuration file.",
        exists=False)] = None,
    db: Annotated[Path | None, typer.Option("--db",
        help="Path to SQLite database file.",
        exists=False)] = None,
    model: Annotated[str | None, typer.Option("--model", "-m",
        help="Override the LLM model.")] = None,
) -> None:
    """Start the Prompt Wizard web server."""
    # Import uvicorn lazily so the CLI stays fast to import
    import uvicorn

    cfg = load_config(_resolve_config_path(config))
    repo = _build_repo(db)
    llm = _make_llm_client(model)
    embedder = DeterministicEmbedder()

    from prompt_wizard.api import create_app

    fastapi_app = create_app(
        config=cfg,
        repository=repo,
        llm=llm,
        embedder=embedder,
    )

    typer.echo(f"Starting Prompt Wizard server at http://{host}:{port}")
    uvicorn.run(
        fastapi_app,
        host=host,
        port=port,
        reload=reload,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()