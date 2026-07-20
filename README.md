# Open-Source Earnings Research

Can open-source adoption reveal corporate growth before financial statements do?

This repository builds an auditable, point-in-time panel and compares open-source signals with
financial and market baselines. It does **not** claim causality or guaranteed investment returns.
The credential-free demo uses deterministic synthetic source fixtures, clearly marked as such;
live collectors cache immutable raw responses separately.

## Reproduce

```powershell
python -m pip install -e ".[dev]"
python -m src.cli phase-1
python -m pytest
```

On systems with GNU Make, use `make phase-1`. Each phase writes validation, run metadata, and a
completion report under `artifacts/phase_N/`. A phase is passed only after mandatory gates succeed.

Synthetic runs are recorded as `demo_passed`, never as empirical phase completion.

## Live collection

Copy `.env.example` values into your environment (the CLI intentionally does not load `.env`
implicitly), then provide an adjusted-price CSV with columns
`ticker,date,adjusted_close,source,retrieved_at`.

```powershell
$env:GITHUB_TOKEN = "..."
$env:SEC_USER_AGENT = "github-earnings-alpha name@example.com"
$env:MARKET_DATA_PATH = "C:\data\adjusted_prices.csv"
python -m src.cli live-preflight
python -m src.cli collect-live-pilot --start 2019-01-01 --end 2025-12-31
```

If sec.gov blocks the execution IP, run the SEC-only command from a permitted network with the same
repository and `.env.local`, then retain both `data/raw/live/sec/` and the normalized output:

```powershell
python -m src.cli collect-live-sec
```

Raw HTTP cache envelopes are immutable, content-addressed by URL and parameters, timestamped, and
never contain authorization headers. Phase outputs may only be called empirically complete when
their completion reports contain `empirical_gate_passed: true`.

## Research rules

- One panel row represents one company earnings event.
- Every feature window ends before its prediction cutoff.
- Raw inputs are immutable and normalized outputs retain source lineage.
- Chronological out-of-sample results are compared against persistence and financial/market models.
- Missing values stay missing; they are never silently converted to zero.

See `docs/data_dictionary.md` and generated reports for definitions and limitations.
