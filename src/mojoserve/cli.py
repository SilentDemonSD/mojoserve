"""Command-line interface for MojoServe."""

from __future__ import annotations

import statistics
from pathlib import Path
from time import perf_counter
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from mojoserve.config import BackendName, MojoServeConfig
from mojoserve.inference import InferenceServer
from mojoserve.logger import configure_logging

app = typer.Typer(no_args_is_help=True, help="MojoServe inference engine.")
console = Console()


@app.command()
def serve(
    model: Path = typer.Argument(..., help="Path to model artifact, usually .onnx for the MVP."),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    backend: BackendName = typer.Option("auto", help="Runtime backend."),
    max_batch_size: int = typer.Option(8, help="Maximum dynamic batch size."),
    batch_timeout_ms: float = typer.Option(2.0, help="Maximum batch wait time in milliseconds."),
    log_level: str = typer.Option("info", help="Logging level."),
) -> None:
    _run_server(
        model,
        host=host,
        port=port,
        backend=backend,
        max_batch_size=max_batch_size,
        batch_timeout_ms=batch_timeout_ms,
        log_level=log_level,
    )


def _run_server(
    model: Path,
    *,
    host: str,
    port: int,
    backend: BackendName,
    max_batch_size: int,
    batch_timeout_ms: float,
    log_level: str,
) -> None:
    from mojoserve.server import create_app

    configure_logging(log_level)
    config = MojoServeConfig.from_model(
        model,
        host=host,
        port=port,
        backend=backend,
        max_batch_size=max_batch_size,
        batch_timeout_ms=batch_timeout_ms,
        log_level=log_level,
    )
    uvicorn.run(create_app(config), host=host, port=port, log_level=log_level)


@app.command()
def benchmark(
    model: Path,
    requests: int = typer.Option(100, help="Number of local requests to run."),
    backend: BackendName = typer.Option("auto", help="Runtime backend."),
    payload: Optional[str] = typer.Option(None, help="JSON payload is planned; MVP uses a sample vector."),
) -> None:
    del payload
    server = InferenceServer.from_model(model, backend=backend)
    latencies: list[float] = []
    sample = {"input": [1, 2, 3, 4]}
    started = perf_counter()
    for _ in range(requests):
        result = server.predict(sample)
        latencies.append(result["latency_ms"])
    elapsed = perf_counter() - started
    table = Table(title="MojoServe Benchmark")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("backend", server.backend.name)
    table.add_row("requests", str(requests))
    table.add_row("mean_latency_ms", f"{statistics.fmean(latencies):.3f}")
    table.add_row("p95_latency_ms", f"{_percentile(latencies, 0.95):.3f}")
    table.add_row("throughput_rps", f"{requests / elapsed:.2f}")
    console.print(table)


@app.command()
def info() -> None:
    console.print("MojoServe 0.1.0")
    console.print("Mojo backend: extension bridge planned in mojo/mojoserve_pkg/public_api.mojo")


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile)))
    return ordered[index]


def main() -> None:
    app()


if __name__ == "__main__":
    main()
