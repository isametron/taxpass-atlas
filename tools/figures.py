"""Figures beyond the overall forest plot (which is src/report/figures.py).

  python -m tools.figures      writes to reports/figures/

- categories_<episode>.png   category pass-through with 95% intervals, one per episode
- backtest_crps.png          leave-one-episode-out scores: model vs baselines
- replay_pit.png             PIT histograms of the replayed forecasts (calibration)
- forecast_2027.png          the locked item forecasts and CPI effects
- tokyo_update.png           Tokyo-to-National rule vs its alternatives

Reads only files under reports/ and forecasts/, so it needs no raw data. Multi-series charts
use the Okabe-Ito colour-blind-safe palette, with a distinct marker per series and a legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.paths import FORECASTS, REPORTS
from src.report.figures import GRID, INK, INK_2, SERIES, SURFACE

MUTED = "#a9a8a2"
OKABE_ITO = {"model": "#0072B2", "rho1": "#E69F00", "rho0": "#009E73", "japan": "#D55E00"}
MARKERS = {"model": "o", "rho1": "s", "rho0": "D", "japan": "^"}
FORECASTS_LABEL = {"hierarchical model": ("model", "Hierarchical model"),
                   "full pass-through (rho=1)": ("rho1", "Full pass-through (ρ = 1)"),
                   "no pass-through (rho=0)": ("rho0", "No pass-through (ρ = 0)"),
                   "Japan 2019 category medians": ("japan", "Japan 2019 category medians")}
EPISODES = {"japan_2019": ("Japan 2019 hike (8→10%)", (-2.0, 3.0)),
            "singapore_2023": ("Singapore 2023 hike (7→8%)", (-4.0, 5.0)),
            "singapore_2024": ("Singapore 2024 hike (8→9%)", (-4.0, 5.0)),
            "india_gst2": ("India GST 2.0 cuts (2025)", (-1.5, 2.0))}
JAPAN_GROUPS = {"食料": "Food", "住居": "Housing", "光熱・水道": "Fuel, light and water",
                "家具・家事用品": "Furniture and household goods", "被服及び履物": "Clothing and footwear",
                "保健医療": "Medical care", "交通・通信": "Transport and communication", "教育": "Education",
                "教養娯楽": "Culture and recreation", "諸雑費": "Miscellaneous"}
INDIA_MISSING = {"5.1.01": "Housing"}
TESTS = {"leave out japan_2019": "Japan 2019", "leave out singapore_2023": "Singapore 2023",
         "leave out singapore_2024": "Singapore 2024", "leave out india_gst2": "India GST 2.0",
         "India held-out categories": "India, held-out categories"}


def _axes(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=0)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path


def _title(fig, text: str, sub: str | None = None, extra: float = 0.0) -> float:
    """Title and optional subtitle at fixed distances from the top; returns the plot area's top."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / h, text, ha="left", va="top", color=INK, fontsize=11, fontweight="bold")
    if sub:
        fig.text(0.01, 1 - 0.36 / h, sub, ha="left", va="top", color=INK_2, fontsize=8.5)
    return 1 - ((0.62 if sub else 0.42) + extra) / h


def category_label(episode: str, code: str, name: str) -> str:
    if episode == "japan_2019":
        return JAPAN_GROUPS.get(str(name).split(" ", 1)[-1], name)
    if episode == "india_gst2":
        return INDIA_MISSING.get(name, name)
    return name


def categories(episode: str, reports: Path = REPORTS, out: Path | None = None) -> Path:
    title, (lo, hi) = EPISODES[episode]
    d = pd.read_csv(reports / "estimates" / f"{episode}_categories.csv", dtype={"category": str})
    d = d.sort_values("category").reset_index(drop=True)
    labels = [f"{category_label(episode, c, n)}  ({k})" for c, n, k in zip(d.category, d.category_name, d.n_items)]
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 0.36 * len(d) + 1.5), dpi=200, facecolor=SURFACE)
    _axes(ax)
    ax.vlines([0, 1], -0.6, len(d) - 0.4, color=INK_2, lw=1, zorder=1)
    cl, ch = d.ci_low.clip(lo, hi), d.ci_high.clip(lo, hi)
    ax.hlines(y, cl, ch, color=SERIES, lw=2, zorder=2, capstyle="round")
    for yi, a, b in zip(y, d.ci_low, d.ci_high):      # arrows where an interval runs off the axis
        if a < lo:
            ax.plot(lo, yi, marker="<", color=SERIES, ms=5, zorder=3)
        if b > hi:
            ax.plot(hi, yi, marker=">", color=SERIES, ms=5, zorder=3)
    inside = d.rho.between(lo, hi)
    ax.scatter(d.rho[inside], y[inside], s=40, color=SERIES, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.set_yticks(y, labels, color=INK, fontsize=8.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, len(d) - 0.2)
    ax.set_xlabel("ρ, share of the tax change reaching prices (95% interval; items in brackets)", color=INK_2, fontsize=8.5)
    ax.text(0, len(d) - 0.35, "none", ha="center", va="bottom", color=INK_2, fontsize=8)
    ax.text(1, len(d) - 0.35, "full", ha="center", va="bottom", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, _title(fig, f"{title}: pass-through by category")))
    return _save(fig, out or reports / "figures", f"categories_{episode}.png")


def backtest_crps(reports: Path = REPORTS, out: Path | None = None) -> Path:
    d = pd.read_csv(reports / "backtests" / "cross_episode.csv")
    tests = [t for t in TESTS if t in set(d.test)]
    y = {t: i for i, t in enumerate(tests[::-1])}
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=200, facecolor=SURFACE)
    _axes(ax)
    offsets = {"model": 0.21, "rho1": 0.07, "rho0": -0.07, "japan": -0.21}
    for name, (key, label) in FORECASTS_LABEL.items():
        g = d[d.forecast == name]
        if g.empty:
            continue
        ax.scatter(g.crps_weighted, [y[t] + offsets[key] for t in g.test], s=34, marker=MARKERS[key],
                   color=OKABE_ITO[key], edgecolor=SURFACE, linewidth=1, zorder=3, label=label)
    ax.set_yticks(list(y.values()), [TESTS[t] for t in y], color=INK, fontsize=9)
    ax.set_xlim(left=0)
    ax.set_xlabel("Precision-weighted CRPS (lower is better)", color=INK_2, fontsize=8.5)
    top = _title(fig, "In every test, a simple ρ = 1 or ρ = 0 rule scores as well as the model or better",
                 "Each row predicts one episode from the others (India: half its categories from the rest)", extra=0.32)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 1 - 0.6 / fig.get_figheight()),
               ncol=4, fontsize=8, frameon=False, labelcolor=INK, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, out or reports / "figures", "backtest_crps.png")


def replay_pit(reports: Path = REPORTS, out: Path | None = None) -> Path:
    runs = [("japan_2019_replay_2019-12_national_items.csv", "Japan 2019, National"),
            ("singapore_2024_replay_2024-03_national_items.csv", "Singapore 2024")]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), dpi=200, facecolor=SURFACE, sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (f, label) in zip(axes, runs):
        _axes(ax, "y")
        pit = pd.read_csv(reports / "replays" / f).pit.dropna()
        ax.hist(pit, bins=bins, density=True, color=SERIES, edgecolor=SURFACE, linewidth=2, zorder=2)
        ax.axhline(1, color=INK_2, lw=1, ls="--", zorder=3)
        ax.set_title(f"{label} ({len(pit)} items)", color=INK, fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_xlabel("PIT value", color=INK_2, fontsize=8.5)
    axes[0].set_ylabel("Density (dashed: calibrated)", color=INK_2, fontsize=8.5)
    top = _title(fig, "Replays: Japan 2019 forecasts too low and too wide; Singapore 2024 forecasts too high",
                 "Calibrated forecasts give a flat histogram (dashed). A central hump means intervals are too wide; "
                 "mass at one end means bias")
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, out or reports / "figures", "replay_pit.png")


def forecast_2027(forecasts: Path = FORECASTS, reports: Path = REPORTS, out: Path | None = None) -> Path:
    fc = pd.read_csv(forecasts / "japan_2027_locked_forecast.csv").sort_values("rho_mu").reset_index(drop=True)
    agg = pd.read_csv(forecasts / "japan_2027_aggregates.csv").set_index("statistic")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.4), dpi=200, facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [2.2, 1]})
    _axes(a1, "y")
    x = np.arange(len(fc))
    a1.fill_between(x, fc.rho_q05, fc.rho_q95, color=SERIES, alpha=0.18, lw=0, label="90% interval")
    a1.fill_between(x, fc.rho_q25, fc.rho_q75, color=SERIES, alpha=0.35, lw=0, label="50% interval")
    a1.plot(x, fc.rho_mu, color=SERIES, lw=2, label="Forecast mean")
    a1.axhline(0, color=INK_2, lw=1)
    a1.axhline(1, color=INK_2, lw=1)
    a1.set_xlim(0, len(fc) - 1)
    a1.set_xlabel(f"{len(fc)} food items, sorted by forecast", color=INK_2, fontsize=8.5)
    a1.set_ylabel("ρ, share of the cut passed on", color=INK_2, fontsize=8.5)
    a1.set_xticks([])
    a1.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK)
    a1.set_title("Items", color=INK, fontsize=9, loc="left")

    _axes(a2)
    rows = [("headline_cpi_effect_pp", "Headline CPI"), ("core_cpi_ex_fresh_effect_pp", "Core CPI\n(ex fresh food)")]
    for i, (k, label) in enumerate(rows[::-1]):
        r = agg.loc[k]
        a2.hlines(i, r.q05, r.q95, color=SERIES, lw=1.5, zorder=2)
        a2.hlines(i, r.q25, r.q75, color=SERIES, lw=5, zorder=2)
        a2.scatter(r["mean"], i, s=36, color=SURFACE, edgecolor=SERIES, linewidth=1.5, zorder=3)
    a2.axvline(0, color=INK_2, lw=1)
    a2.set_yticks(range(len(rows)), [lab for _, lab in rows[::-1]], color=INK, fontsize=8.5)
    a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlabel("Effect, percentage points\n(thick 50%, thin 90%)", color=INK_2, fontsize=8)
    a2.set_title("CPI effects", color=INK, fontsize=9, loc="left")
    top = _title(fig, "Locked forecast for April 2027: little pass-through expected, with wide uncertainty",
                 f"Food basket ρ {agg.loc['food_basket_rho', 'mean']:.2f} (90%: {agg.loc['food_basket_rho', 'q05']:.2f} to "
           f"{agg.loc['food_basket_rho', 'q95']:.2f}); conditional on the cut being enacted")
    fig.tight_layout(rect=(0, 0, 1, top))
    return _save(fig, out or reports / "figures", "forecast_2027.png")


def tokyo_update(reports: Path = REPORTS, out: Path | None = None) -> Path:
    d = pd.read_csv(reports / "backtests" / "tokyo_national.csv")
    panels = [(t, "National item m/m change, 2025-26" if "m/m" in t else "National ρ, Oct 2019 tax hike") for t in d.test.unique()]
    fig, axes = plt.subplots(1, len(panels), figsize=(8.0, 2.6), dpi=200, facecolor=SURFACE)
    for ax, (test, label) in zip(np.atleast_1d(axes), panels):
        _axes(ax)
        g = d[d.test == test].iloc[::-1]
        colors = [SERIES if "frozen rule" in f else MUTED for f in g.forecast]
        ax.barh(range(len(g)), g.crps_weighted, color=colors, height=0.6, zorder=2)
        for i, v in enumerate(g.crps_weighted):
            ax.text(v, i, f" {v:.2f}", va="center", color=INK, fontsize=8)
        ax.set_yticks(range(len(g)), [f.replace(" (frozen rule)", "\n(frozen rule)") for f in g.forecast], color=INK, fontsize=8)
        ax.set_xlim(0, g.crps_weighted.max() * 1.25)
        ax.set_title(label, color=INK, fontsize=9, loc="left")
        ax.set_xlabel("CRPS (lower is better)", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, _title(fig, "Updating the National forecast with Tokyo's earlier print cuts error substantially")))
    return _save(fig, out or reports / "figures", "tokyo_update.png")


def main() -> None:
    paths = [categories(e) for e in EPISODES] + [backtest_crps(), replay_pit(), forecast_2027(), tokyo_update()]
    for p in paths:
        print("wrote", p.relative_to(REPORTS.parent).as_posix())


if __name__ == "__main__":
    main()
