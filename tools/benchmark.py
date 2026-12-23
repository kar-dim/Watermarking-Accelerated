#!/usr/bin/env python3
"""Run the CLI backends and generate thesis_data benchmark figures."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "thesis_data"
BACKENDS = {
    "eigen": ROOT / "x64" / "EIGEN_AVX512_Release" / "Watermarking-CLI.exe",
    "cuda": ROOT / "x64" / "CUDA_Release" / "Watermarking-CLI.exe",
    "opencl": ROOT / "x64" / "OPENCL_Release" / "Watermarking-CLI.exe",
}
EIGEN_AVX2 = ROOT / "x64" / "EIGEN_Release" / "Watermarking-CLI.exe"
# Windows exit code of the AVX-512 build on a CPU without AVX-512
ILLEGAL_INSTRUCTION = 0xC000001D
BACKEND_LABELS = {"eigen": "CPU", "cuda": "CUDA", "opencl": "OpenCL"}
RESOLUTIONS = ("480p", "720p", "1080p", "4K")


def run_cli(backend: str, command: list[str], **options) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, cwd=ROOT, check=True, **options)
    except subprocess.CalledProcessError as error:
        if backend == "eigen" and error.returncode == ILLEGAL_INSTRUCTION:
            raise RuntimeError("this CPU has no AVX-512, rerun with --eigen-avx2") from error
        raise


def run_benchmarks(
    executables: dict[str, Path], device_ids: dict[str, int | None], loops: int | None, backends: list[str], result_name: str | None, repeats: int
) -> None:
    BENCHMARK_DIR.mkdir(exist_ok=True)
    for backend in backends:
        executable = executables[backend]
        if not executable.is_file():
            raise FileNotFoundError(f"Missing {backend} Release CLI: {executable}")
        output = BENCHMARK_DIR / f"{result_name or backend}.csv"
        command = [str(executable), "--bench"]
        if loops is not None:
            command.extend(("--benchmark_loops", str(loops)))
        if device_ids.get(backend) is not None:
            command.extend(("--gpu_device_id", str(device_ids[backend])))
        with tempfile.TemporaryDirectory() as scratch:
            runs = [output] if repeats == 1 else [Path(scratch) / f"run{run + 1}.csv" for run in range(repeats)]
            for run, path in enumerate(runs):
                suffix = f" (run {run + 1}/{repeats})" if repeats > 1 else ""
                print(f"\n=== Running {BACKEND_LABELS[backend]} benchmark{suffix} ===", flush=True)
                run_cli(backend, command + ["--benchmark_output_path", str(path)])
            if repeats > 1:
                write_median_run(runs, output)
                print(f"Median of {repeats} runs written to {output}", flush=True)


def write_median_run(runs: list[Path], output: Path) -> None:
    tables = []
    for path in runs:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames
            tables.append(list(reader))
    if len({len(table) for table in tables}) != 1:
        raise RuntimeError("benchmark runs wrote different numbers of rows")
    rows = []
    for cells in zip(*tables):
        if len({(row["p"], row["resolution"], row["operation"]) for row in cells}) != 1:
            raise RuntimeError("benchmark runs list their cases in different orders")
        # the whole row of the median run keeps its fps and seconds consistent
        rows.append(sorted(cells, key=lambda row: float(row["fps"]))[len(cells) // 2])
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_results() -> dict[str, list[dict[str, str]]]:
    results: dict[str, list[dict[str, str]]] = {}
    required_columns = {"backend", "device", "p", "resolution", "operation", "fps", "loops"}
    for backend in BACKENDS:
        csv_path = BENCHMARK_DIR / f"{backend}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing benchmark data: {csv_path}. Run with --run first.")
        with csv_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            missing = required_columns.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
            rows = list(reader)
        if len(rows) != 32:
            raise ValueError(f"Expected 32 rows in {csv_path}, found {len(rows)}")
        results[backend] = rows
    return results


def list_gpus(executables: dict[str, Path], backends: list[str]) -> None:
    for backend in backends:
        executable = executables[backend]
        if not executable.is_file():
            raise FileNotFoundError(f"Missing {backend} Release CLI: {executable}")
        print(f"\n{BACKEND_LABELS[backend]} devices:", flush=True)
        result = run_cli(backend, [str(executable), "--list-gpu"], capture_output=True, text=True, encoding="utf-8")
        print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr, flush=True)


def load_figure_style():
    try:
        import figure_style
    except ImportError as error:
        raise RuntimeError("Figure generation requires matplotlib: python -m pip install -r tools/requirements.txt") from error
    return figure_style


def generate_figures(results: dict[str, list[dict[str, str]]]) -> None:
    style = load_figure_style()
    backends = ("cuda", "opencl", "eigen")
    speeds = {(backend, int(row["p"]), row["resolution"], row["operation"]): float(row["fps"]) for backend in backends for row in results[backend]}
    # the four figures are shown side by side and share one scale
    axis_end = max(speeds.values()) * 1.16
    width, row_height, bar = 310.0, 34.0, 0.29
    left, plot_width, plot_height = 36.0, width - 36.0 - 8.0, row_height * len(RESOLUTIONS)
    bottoms = {"detect": 32.0, "embed": 32.0 + plot_height + 24.0}
    height = bottoms["embed"] + plot_height + 62.0

    for figure_number, p in enumerate((3, 5, 7, 9), start=1):
        figure = style.new_figure(width, height)
        for operation, title in (("embed", "Embedding"), ("detect", "Detection")):
            axes = style.place_axes(figure, left, bottoms[operation], plot_width, plot_height)
            for index, backend in enumerate(backends):
                missing = [resolution for resolution in RESOLUTIONS if (backend, p, resolution, operation) not in speeds]
                if missing:
                    raise ValueError(f"{backend}.csv has no p={p} {operation} results for {', '.join(missing)}")
                values = [speeds[backend, p, resolution, operation] for resolution in RESOLUTIONS]
                style.bars(axes, [row + (index - 1) * (bar + 0.02) for row in range(len(RESOLUTIONS))], values, bar, style.SERIES[backend])
            axes.set_xlim(0, axis_end)
            axes.set_ylim(len(RESOLUTIONS) - 0.5, -0.5)
            axes.set_yticks(range(len(RESOLUTIONS)), RESOLUTIONS)
            style.style_bars(axes)
            style.panel_title(axes, f"{title}, p = {p}")
            if operation == "detect":
                axes.set_xlabel("Frames per second (higher is faster)", fontsize=style.LABEL_SIZE, color=style.TEXT)
            else:
                axes.tick_params(axis="x", labelbottom=False)
        style.legend(figure, [(f"{BACKEND_LABELS[backend]}, {results[backend][0]['device']}, {results[backend][0]['loops']} loops", style.SERIES[backend])
                              for backend in backends], columns=1)
        output_path = BENCHMARK_DIR / f"{figure_number}.png"
        style.save_png(figure, output_path)
        print(f"Wrote {output_path}")


def generate_ui_figure() -> None:
    style = load_figure_style()
    csv_path = BENCHMARK_DIR / "ui_bench.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing UI benchmark data: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = {"backend", "device", "score"}.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    series = {"CUDA": style.SERIES["cuda"], "OpenCL": style.SERIES["opencl"], "CPU": style.SERIES["eigen"]}
    groups = [(backend, sorted((row for row in rows if row["backend"] == backend), key=lambda row: -int(row["score"]))) for backend in series]
    groups = [(backend, members) for backend, members in groups if members]
    row_height, left, bottom = 17.0, 134.0, 32.0
    count = sum(len(members) for _, members in groups)
    plot_width, plot_height = style.WIDTH - left - 8.0, row_height * count
    figure = style.new_figure(style.WIDTH, bottom + plot_height + 26.0)
    axes = style.place_axes(figure, left, bottom, plot_width, plot_height)
    names: list[str] = []
    for backend, members in groups:
        if names:
            axes.axhline(len(names) - 0.5, color=style.GRID, linewidth=0.9)
        style.bars(axes, range(len(names), len(names) + len(members)), [int(row["score"]) for row in members], 0.62, series[backend])
        names.extend(row["device"] for row in members)
    axes.set_xlim(0, max(int(row["score"]) for row in rows) * 1.1)
    axes.set_ylim(count - 0.5, -0.5)
    axes.set_yticks(range(count), names)
    style.style_bars(axes)
    axes.set_xlabel("Benchmark score (higher is better)", fontsize=style.LABEL_SIZE, color=style.TEXT)
    style.legend(figure, [(backend, series[backend]) for backend, _ in groups], columns=len(groups))
    output_path = BENCHMARK_DIR / "5.png"
    style.save_png(figure, output_path)
    print(f"Wrote {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true", help="run the selected Release CLIs, then generate figures")
    action.add_argument("--list-gpu", action="store_true", help="list device indices/names from the selected Release CLIs, then exit")
    action.add_argument("--figures", action="store_true", help="generate figures from existing CSV files only")
    action.add_argument(
        "--figure-ui-benchmarks",
        "--ui-figure",
        action="store_true",
        dest="ui_figure",
        help="generate GUI benchmark figure (5.png) from ui_bench.csv",
    )
    # CUDA and OpenCL number the GPUs differently, each backend gets its own index
    parser.add_argument("--cuda-device-id", type=int, help="GPU index for the CUDA benchmark (default: 0)")
    parser.add_argument("--opencl-device-id", type=int, help="GPU index for the OpenCL benchmark (default: 0)")
    parser.add_argument("--backend", nargs="+", choices=tuple(BACKENDS), default=list(BACKENDS), help="backends to run/list (default: all three)")
    parser.add_argument("--result-name", help="separate CSV stem for one backend, e.g. opencl_arc_a380 (requires --run --backend opencl)")
    parser.add_argument("--no-figures", action="store_true", help="run benchmarks without regenerating CLI figures 1-4 (requires --run)")
    parser.add_argument("--loops", type=int, help="iterations per measurement for each backend (requires --run)")
    parser.add_argument("--repeats", type=int, help="odd number of sweeps per backend, each case keeps the row of its median FPS run (requires --run)")
    parser.add_argument("--eigen-avx2", action="store_true", help="use the AVX2 Eigen build (EIGEN_Release) on CPUs without AVX-512")
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    executables = {**BACKENDS, "eigen": EIGEN_AVX2} if arguments.eigen_avx2 else BACKENDS
    try:
        if arguments.loops is not None and (not arguments.run or arguments.loops <= 0):
            raise ValueError("--loops requires --run and a positive integer")
        if arguments.repeats is not None and (not arguments.run or arguments.repeats <= 0 or arguments.repeats % 2 == 0):
            raise ValueError("--repeats requires --run and a positive odd integer")
        if arguments.no_figures and not arguments.run:
            raise ValueError("--no-figures requires --run")
        if arguments.result_name is not None:
            if not arguments.run or len(arguments.backend) != 1:
                raise ValueError("--result-name requires --run and exactly one --backend")
            if not re.fullmatch(re.escape(arguments.backend[0]) + r"_[A-Za-z0-9_-]+", arguments.result_name):
                raise ValueError("--result-name must start with BACKEND_ and contain only letters, digits, underscores, or hyphens")
        if arguments.list_gpu:
            list_gpus(executables, arguments.backend)
            return 0
        if arguments.ui_figure:
            generate_ui_figure()
            return 0
        if arguments.run:
            device_ids = {"cuda": arguments.cuda_device_id, "opencl": arguments.opencl_device_id}
            run_benchmarks(executables, device_ids, arguments.loops, arguments.backend, arguments.result_name, arguments.repeats or 1)
            if arguments.no_figures:
                return 0
        generate_figures(read_results())
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
