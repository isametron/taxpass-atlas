# TaxPass Atlas

TaxPass Atlas measures how much of a consumption tax change reaches shop prices. It estimates item-level pass-through (ρ, the share of the tax change that shows up in prices) for Japan's 2019 hike, Singapore's 2023 and 2024 hikes and India's GST 2.0 cuts (2025). From those estimates it makes a forecast for Japan's food tax cut on 1 April 2027 (8% → 1%).

The forecast was locked on 8 Nov 2026 and time-stamped in Bitcoin through OpenTimestamps. It is conditional on the cut being enacted. It will be scored on the April–June 2027 CPI releases by a scorer that already exists and has been run on past episodes.

See `concordances/README.md` for what is verified in the item mappings.

## Setup
```bash
uv venv --python 3.12 .venv
uv pip sync requirements.lock --python .venv/Scripts/python.exe
cp .env.example .env   # add ESTAT_APP_ID, MOSPI_EMAIL, MOSPI_PASSWORD
```
Commands below assume the venv is active. Otherwise replace `python` with `.venv/Scripts/python.exe`.

## Data
```bash
python -m src.fetch.singstat          # Singapore CPI (no key)
python -m src.fetch.estat discover    # list e-Stat CPI tables
python -m src.fetch.estat cpi2025     # Japan 2025-base CPI, national + Tokyo
python -m src.fetch.estat cpi2020     # Japan 2020-base CPI (for the 2019 episode)
python -m src.fetch.estat retail      # Tokyo retail prices (charm-pricing feature)
python -m src.fetch.japan_items       # 2025-base item weights and classes
python -m src.fetch.mospi             # India item CPI (needs MoSPI account)
python -m src.fetch.boj               # Japan CGPI excluding consumption tax (no key)
python -m src.fetch.wpi               # India WPI, base 2011-12 (no key)
python -m src.concord.japan           # Japan concordance + rate flags
python -m src.concord.singapore       # Singapore GST flags
```
Raw downloads go to `data/raw/` and are git-ignored. Their URLs and SHA-256 hashes are recorded in `data/raw/MANIFEST.json`, which is committed.

## Rebuild everything
```bash
python -m tools.pipeline              # panels, estimates, backtests, replays, figures, tables
python -m tools.pipeline --check      # run twice; every output must be byte-identical
```
The pipeline rebuilds the 2027 forecast in a temporary folder and compares it with the locked files; it never writes to `forecasts/`. Output hashes go to `reports/OUTPUTS.sha256`.

Individual steps:
```bash
python -m src.panel                   # estimation panels, one per episode
python -m src.passthrough.run         # item, category and overall estimates -> reports/estimates/
python -m src.backtest.cross_episode  # leave-one-episode-out scores against baselines
python -m src.backtest.tokyo_national # Tokyo-to-National updating rule
python -m src.backtest.injection      # fake-shock test of the 2027 extraction formula
python -m src.report.figures          # overall forest plot
python -m tools.figures               # category, backtest, replay, forecast and Tokyo figures
python -m tools.tables                # Markdown tables for the paper -> reports/tables/
```

## The locked 2027 forecast
`forecasts/` holds the item forecasts, eating-out spillovers and CPI aggregates. `config/japan_2027_protocol.yaml` fixes how they will be scored. `forecasts/LOCK_MANIFEST.json` records their SHA-256 hashes and a hash of all code under `src/` and `config/`. `LOCK_MANIFEST.json.ots` is the OpenTimestamps receipt, anchored in Bitcoin blocks 975079–975088.

```bash
python -m tools.lock_receipt verify   # every locked file still matches
python -m tools.lock_receipt upgrade  # fetch Bitcoin proof for a pending receipt (Windows-safe)
```

**Do not change anything under `src/` or `config/`.** Doing so changes the code hash, and the scorer will refuse to run (see below). New code goes in `tools/`. The lock commit is `23b7faf`.

## Scoring the 2027 forecast
```bash
python -m tools.score_2027 --month 2027-04 --source tokyo             # early read, late April 2027
python -m tools.score_2027 --month 2027-04 --source national          # interim, May 2027
python -m tools.score_2027 --month 2027-06 --source national --fetch  # final, after June National CPI
```
The scorer first checks the lock, including the code hash, and stops on any mismatch. It then runs the locked extraction on the months published so far, and scores items, CPI aggregates and spillovers against ρ = 1 and ρ = 0. Reports go to `reports/score_2027/`. If the enacted rate or date differs, use `--new-rate` or `--event-month`. Interim scores, Tokyo scores and months without CGPI data are labelled in the report.

Replays run the same scorer on past episodes, using forecasts locked the same way:
```bash
python -m tools.build_replays         # rebuild tests/fixtures/*_replay (needs data/processed)
python -m tools.score_2027 --replay tests/fixtures/japan_2019_replay --month 2019-12 --source national
```

## Tests
```bash
python -m pytest
```
