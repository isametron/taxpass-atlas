"""Markdown tables for the paper, built from reports/ and forecasts/.

  python -m tools.tables      writes reports/tables/*.md

Numbers are rounded for reading; the CSVs they come from keep full precision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import FORECASTS, REPORTS

EPISODE_NAMES = {"japan_2019": "Japan 2019 (8→10%)", "singapore_2023": "Singapore 2023 (7→8%)",
                 "singapore_2024": "Singapore 2024 (8→9%)", "india_gst2": "India GST 2.0 (2025)"}
TESTS = {"leave out japan_2019": "Japan 2019", "leave out singapore_2023": "Singapore 2023",
         "leave out singapore_2024": "Singapore 2024", "leave out india_gst2": "India GST 2.0",
         "India held-out categories": "India, held-out categories"}
FORECAST_NAMES = {"hierarchical model": "Model", "full pass-through (rho=1)": "ρ = 1",
                  "no pass-through (rho=0)": "ρ = 0", "Japan 2019 category medians": "Japan 2019 medians"}


def md(df: pd.DataFrame, digits: int = 2) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows]) + "\n"


def _ci(lo, hi) -> list[str]:
    return [f"{a:.2f} to {b:.2f}" for a, b in zip(lo, hi)]


def estimates(reports: Path) -> str:
    d = pd.read_csv(reports / "estimates" / "overall.csv")
    t = pd.DataFrame({"Episode": d.episode.map(EPISODE_NAMES), "Items": d.group, "n": d.n_items, "ρ": d.rho,
                      "95% interval": _ci(d.ci_low, d.ci_high), "Placebo p": d.p_placebo})
    return md(t)


def robustness(reports: Path) -> str:
    d = pd.read_csv(reports / "estimates" / "robustness.csv")
    t = d.pivot(index="episode", columns="spec", values="rho").reindex(list(EPISODE_NAMES))
    t.index = t.index.map(EPISODE_NAMES)
    order = ["baseline", "flat_trend", "no_controls", "no_cost_control", "unweighted_items"]
    t = t[[c for c in order if c in t.columns]].rename(columns=lambda c: c.replace("_", " "))
    return md(t.reset_index().rename(columns={"episode": "Episode"}))


def backtests(reports: Path) -> str:
    d = pd.read_csv(reports / "backtests" / "cross_episode.csv")
    t = pd.DataFrame({"Test": d.test.map(TESTS), "Forecast": d.forecast.map(FORECAST_NAMES), "n": d.n,
                      "CRPS (weighted)": d.crps_weighted, "50% cover": d.coverage_50, "90% cover": d.coverage_90,
                      "Model skill vs this": d.model_skill_vs_this_crps_weighted})
    return md(t)


def tokyo(reports: Path) -> str:
    d = pd.read_csv(reports / "backtests" / "tokyo_national.csv")
    t = pd.DataFrame({"Test": d.test, "Forecast": d.forecast, "n": d.n, "CRPS (weighted)": d.crps_weighted,
                      "50% cover": d.coverage_50, "90% cover": d.coverage_90})
    return md(t)


def injection(reports: Path) -> str:
    d = pd.read_csv(reports / "backtests" / "injection.csv")
    t = pd.DataFrame({"Sample": d["sample"], "n": d.n, "Bias": d.bias, "RMSE": d.rmse,
                      "50% cover": d.coverage_50, "90% cover": d.coverage_90})
    return md(t)


def forecast(forecasts: Path) -> str:
    d = pd.read_csv(forecasts / "japan_2027_aggregates.csv")
    names = {"headline_cpi_effect_pp": "Headline CPI effect (pp)", "core_cpi_ex_fresh_effect_pp": "Core CPI effect, ex fresh food (pp)",
             "food_basket_rho": "Food basket ρ", "wedge_grocery_minus_eat_in_pp": "Grocery minus eat-in (pp)"}
    t = pd.DataFrame({"Statistic": d.statistic.map(names), "Mean": d["mean"],
                      "50% interval": _ci(d.q25, d.q75), "90% interval": _ci(d.q05, d.q95)})
    return md(t)


def replays(reports: Path) -> str:
    rows = []
    for f in sorted((reports / "replays").glob("*_scores.csv")):
        d = pd.read_csv(f)
        stem = f.name.removesuffix("_scores.csv")
        for r in d.itertuples(index=False):
            rows.append({"Replay": stem, "Forecast": r.forecast, "n": r.n, "CRPS (weighted)": r.crps_weighted,
                         "50% cover": r.coverage_50, "90% cover": r.coverage_90})
    return md(pd.DataFrame(rows))


TABLES = {"estimates": estimates, "robustness": robustness, "backtests": backtests, "tokyo_update": tokyo,
          "fake_shock": injection, "replays": replays}


def build(reports: Path = REPORTS, forecasts: Path = FORECASTS, out: Path | None = None) -> list[Path]:
    out = out or reports / "tables"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in TABLES.items():
        p = out / f"{name}.md"
        p.write_bytes(fn(reports).encode("utf-8"))
        paths.append(p)
    p = out / "forecast_2027.md"
    p.write_bytes(forecast(forecasts).encode("utf-8"))
    return paths + [p]


def main() -> None:
    for p in build():
        print("wrote", p.relative_to(REPORTS.parent).as_posix())


if __name__ == "__main__":
    main()
