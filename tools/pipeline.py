"""Rebuild every output from data/processed: estimates, backtests, replays, figures, tables.

  python -m tools.pipeline            run every step once
  python -m tools.pipeline --check    run twice and confirm the outputs are byte-identical

Fetching is not part of the pipeline (see the README). The 2027 forecast is rebuilt in a
temporary folder and compared with the locked files; forecasts/ is never written. If the
rebuild differs (say, after a data revision), the locked forecast still stands and the
difference is reported.

Hashes of every output are written to reports/OUTPUTS.sha256.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from src.forecast import lock
from src.paths import FORECASTS, REPORTS, ROOT

STEPS = [
    ("panels", ["src.panel"]),
    ("estimates", ["src.passthrough.run"]),
    ("cross-episode backtests", ["src.backtest.cross_episode"]),
    ("Tokyo-National backtests", ["src.backtest.tokyo_national"]),
    ("fake-shock test", ["src.backtest.injection"]),
    ("replay Japan 2019, Tokyo Oct", ["tools.score_2027", "--replay", "tests/fixtures/japan_2019_replay", "--month", "2019-10", "--source", "tokyo"]),
    ("replay Japan 2019, National", ["tools.score_2027", "--replay", "tests/fixtures/japan_2019_replay", "--month", "2019-12", "--source", "national"]),
    ("replay Singapore 2024", ["tools.score_2027", "--replay", "tests/fixtures/singapore_2024_replay", "--month", "2024-03", "--source", "national"]),
    ("overall figure", ["src.report.figures"]),
    ("other figures", ["tools.figures"]),
    ("paper tables", ["tools.tables"]),
]
LOCKED = ("japan_2027_locked_forecast.csv", "japan_2027_spillover_forecast.csv", "japan_2027_aggregates.csv")
OUTPUT_DIRS = ("estimates", "backtests", "replays", "figures", "tables")
HASHES = REPORTS / "OUTPUTS.sha256"


def rebuild_forecast(out: Path) -> None:
    """Write the forecast CSVs exactly as src.forecast.japan_2027 does, but into `out`."""
    from src.forecast.japan_2027 import build
    fc, spill, agg, _ = build()
    for df, name in zip((fc, spill, agg), LOCKED):
        df.to_csv(out / name, index=False, lineterminator="\n", encoding="utf-8", float_format="%.6f")


def compare_forecast(rebuilt: Path, locked: Path = FORECASTS) -> list[str]:
    """Names of locked forecast files whose rebuild differs (empty means identical)."""
    return [n for n in LOCKED if lock.sha256_file(rebuilt / n) != lock.sha256_file(locked / n)]


def output_hashes(reports: Path = REPORTS) -> dict[str, str]:
    files = sorted(p for d in OUTPUT_DIRS for p in (reports / d).rglob("*") if p.is_file())
    return {p.relative_to(reports).as_posix(): lock.sha256_file(p) for p in files}


def run_once() -> list[str]:
    """Run every step; returns locked forecast files whose rebuild differs."""
    for i, (label, args) in enumerate(STEPS, 1):
        t = time.perf_counter()
        print(f"\n[{i}/{len(STEPS) + 1}] {label}", flush=True)
        subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT)
        print(f"    {time.perf_counter() - t:.0f}s", flush=True)
    print(f"\n[{len(STEPS) + 1}/{len(STEPS) + 1}] rebuild the 2027 forecast and compare with the lock", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        rebuild_forecast(Path(tmp))
        differs = compare_forecast(Path(tmp))
    print("    rebuilt forecast matches the locked files" if not differs
          else f"    WARNING: rebuilt forecast differs from the lock in {', '.join(differs)}; the locked forecast still stands")
    hashes = output_hashes()
    HASHES.write_bytes("".join(f"{h}  {p}\n" for p, h in hashes.items()).encode())
    print(f"    {len(hashes)} outputs hashed in {HASHES.relative_to(ROOT)}")
    return differs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="run twice and compare every output")
    args = ap.parse_args(argv)
    differs = run_once()
    if not args.check:
        return
    first = output_hashes()
    print("\n=== second run ===")
    run_once()
    second = output_hashes()
    changed = sorted(p for p in first.keys() | second.keys() if first.get(p) != second.get(p))
    if changed or differs:
        raise SystemExit("not reproducible: " + ", ".join(changed + [f"forecasts/{d}" for d in differs]))
    print(f"\nreproducible: {len(first)} outputs byte-identical across two runs; forecast matches the lock")


if __name__ == "__main__":
    main()
