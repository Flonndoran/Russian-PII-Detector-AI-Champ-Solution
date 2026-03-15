"""CLI: start the FastAPI proxy gateway."""

from __future__ import annotations

import typer
import uvicorn

app = typer.Typer(help="Start the PDN Masker proxy gateway.")


@app.command()
def main(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8080, help="Bind port"),
    workers: int = typer.Option(1, help="Number of uvicorn workers"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes (dev only)"),
) -> None:
    uvicorn.run(
        "src.proxy.gateway:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    app()
