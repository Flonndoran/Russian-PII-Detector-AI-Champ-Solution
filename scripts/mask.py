"""CLI: mask PII in text read from stdin or a file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from src.pipeline.pipeline import PiiPipeline
from src.rules.regex_detector import RegexDetector

app = typer.Typer(help="Mask PII in text (stdin JSON or file).")
console = Console()


@app.command()
def main(
    input_file: Path | None = typer.Argument(None, help="JSON file with 'text' field"),
    output_json: bool = typer.Option(False, "--json", help="Output full JSON result"),
) -> None:
    pipeline = PiiPipeline(detectors=[RegexDetector()], confidence_threshold=0.0)

    if input_file:
        raw = json.loads(input_file.read_text(encoding="utf-8"))
        text: str = raw["text"]
    else:
        raw = json.loads(sys.stdin.read())
        text = raw["text"]

    result = pipeline.mask(text)

    if output_json:
        console.print_json(result.model_dump_json(indent=2))
    else:
        console.print(result.masked_text)


if __name__ == "__main__":
    app()
