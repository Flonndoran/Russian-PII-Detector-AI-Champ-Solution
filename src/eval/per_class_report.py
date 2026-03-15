"""
Per-class (per-category) NER evaluation report.

Builds a structured breakdown from the ``NerScores.per_category`` dict
that is populated by ``StrictSpanEvaluator`` / ``evaluate_corpus``.

Provides:
- ``ClassReport``          — typed record for one category's metrics
- ``build_per_class_report`` — convert NerScores → list[ClassReport]
- ``print_report``         — render a rich table to stdout
- ``report_to_dict``       — export as plain dict (for JSON logging)

Usage
─────
    from src.eval.strict_f1 import StrictSpanEvaluator
    from src.eval.per_class_report import build_per_class_report, print_report

    evaluator = StrictSpanEvaluator()
    evaluator.add_corpus(gold_corpus, pred_corpus)
    scores = evaluator.compute()

    report = build_per_class_report(scores)
    print_report(report)                  # rich table to stdout
    data = report_to_dict(report)         # dict for MLflow / W&B logging
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.eval.metrics import NerScores


@dataclass(frozen=True)
class ClassReport:
    """Metrics for a single entity category."""

    label: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    support: int  # total gold spans for this category


def build_per_class_report(
    scores: NerScores,
    *,
    sort_by: str = "label",
    min_support: int = 0,
) -> list[ClassReport]:
    """Convert ``NerScores.per_category`` into a sorted list of ``ClassReport``.

    Parameters
    ----------
    scores:
        Output of ``StrictSpanEvaluator.compute()`` or ``evaluate_corpus()``.
        Must have ``per_category`` populated.
    sort_by:
        Column to sort by: ``"label"`` | ``"f1"`` | ``"support"``.
    min_support:
        Exclude categories with fewer gold spans than this threshold.

    Returns
    -------
    list[ClassReport]
        One entry per category present in gold or predictions.
    """
    rows: list[ClassReport] = []

    for label, cat_scores in scores.per_category.items():
        support = cat_scores.tp + cat_scores.fn
        if support < min_support:
            continue
        rows.append(
            ClassReport(
                label=label,
                tp=cat_scores.tp,
                fp=cat_scores.fp,
                fn=cat_scores.fn,
                precision=cat_scores.precision,
                recall=cat_scores.recall,
                f1=cat_scores.f1,
                support=support,
            )
        )

    key_fn: dict[str, object] = {
        "label": lambda r: r.label,
        "f1": lambda r: -r.f1,
        "support": lambda r: -r.support,
    }
    rows.sort(key=key_fn.get(sort_by, key_fn["label"]))  # type: ignore[arg-type]
    return rows


def print_report(
    report: Sequence[ClassReport],
    micro_scores: NerScores | None = None,
    *,
    title: str = "NER Evaluation — Per-Class Report (Strict Micro-F1)",
) -> None:
    """Render a rich table to stdout.

    Parameters
    ----------
    report:
        Output of ``build_per_class_report()``.
    micro_scores:
        When provided, a MICRO row is appended at the bottom.
    title:
        Table title string.
    """
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title=title, show_lines=False)
        table.add_column("Category", style="cyan", no_wrap=True)
        table.add_column("P", justify="right")
        table.add_column("R", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("TP", justify="right", style="green")
        table.add_column("FP", justify="right", style="red")
        table.add_column("FN", justify="right", style="yellow")
        table.add_column("Support", justify="right")

        for row in report:
            table.add_row(
                row.label,
                f"{row.precision:.4f}",
                f"{row.recall:.4f}",
                f"{row.f1:.4f}",
                str(row.tp),
                str(row.fp),
                str(row.fn),
                str(row.support),
            )

        if micro_scores is not None:
            table.add_section()
            table.add_row(
                "[bold]MICRO[/bold]",
                f"[bold]{micro_scores.precision:.4f}[/bold]",
                f"[bold]{micro_scores.recall:.4f}[/bold]",
                f"[bold]{micro_scores.f1:.4f}[/bold]",
                f"[bold]{micro_scores.tp}[/bold]",
                f"[bold]{micro_scores.fp}[/bold]",
                f"[bold]{micro_scores.fn}[/bold]",
                f"[bold]{micro_scores.tp + micro_scores.fn}[/bold]",
            )

        Console().print(table)

    except ImportError:
        # Fallback plain-text table when rich is not installed
        header = f"{'Category':<40} {'P':>7} {'R':>7} {'F1':>7} {'TP':>5} {'FP':>5} {'FN':>5} {'Sup':>5}"
        print(f"\n{title}")
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for row in report:
            print(
                f"{row.label:<40} {row.precision:>7.4f} {row.recall:>7.4f} {row.f1:>7.4f}"
                f" {row.tp:>5} {row.fp:>5} {row.fn:>5} {row.support:>5}"
            )
        if micro_scores is not None:
            print("-" * len(header))
            print(
                f"{'MICRO':<40} {micro_scores.precision:>7.4f}"
                f" {micro_scores.recall:>7.4f} {micro_scores.f1:>7.4f}"
                f" {micro_scores.tp:>5} {micro_scores.fp:>5} {micro_scores.fn:>5}"
                f" {micro_scores.tp + micro_scores.fn:>5}"
            )


def report_to_dict(
    report: Sequence[ClassReport],
    micro_scores: NerScores | None = None,
) -> dict[str, dict[str, float | int]]:
    """Export report as a nested dict suitable for JSON / MLflow logging.

    Returns
    -------
    dict
        ``{"CATEGORY": {"precision": ..., "recall": ..., "f1": ...,
                        "tp": ..., "fp": ..., "fn": ..., "support": ...},
           "MICRO": {...}}``
    """
    result: dict[str, dict[str, float | int]] = {}
    for row in report:
        result[row.label] = {
            "precision": row.precision,
            "recall": row.recall,
            "f1": row.f1,
            "tp": row.tp,
            "fp": row.fp,
            "fn": row.fn,
            "support": row.support,
        }
    if micro_scores is not None:
        result["MICRO"] = {
            "precision": micro_scores.precision,
            "recall": micro_scores.recall,
            "f1": micro_scores.f1,
            "tp": micro_scores.tp,
            "fp": micro_scores.fp,
            "fn": micro_scores.fn,
            "support": micro_scores.tp + micro_scores.fn,
        }
    return result
