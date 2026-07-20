# Empirical completion blockers

The software and synthetic reproduction path are complete, but the research acceptance gates from
the project specification cannot honestly be certified on synthetic fixtures.

## Required external inputs

- `GITHUB_TOKEN` with public-repository read access. Unauthenticated GitHub REST limits are too low
  for 25 companies, two years of history, and the required PR/issue/contributor coverage.
- `SEC_USER_AGENT` containing a real application/contact identity, as required for compliant SEC
  automated access.
- A historical adjusted-price source (or supplied dataset) for announcement abnormal returns.
- Historical earnings announcement timestamps where filing acceptance is not an adequate proxy.

## Current state

- `python -m src.cli demo` reproduces all representative datasets, models, robustness artifacts,
  API responses, website, and reports without credentials.
- Every generated row is marked `is_synthetic`; reports explicitly prohibit empirical inference.
- Synthetic passes demonstrate software behavior only and must not be represented as Phase 1–4
  empirical gate completion.

## Smallest unblock

Provide `GITHUB_TOKEN` and `SEC_USER_AGENT`, and select or provide an adjusted-price data source.
Then run the live collectors, rerun leakage/coverage gates, freeze a new real-data holdout, and only
mark phase reports passed if every original threshold succeeds.

