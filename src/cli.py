from __future__ import annotations

import argparse
from datetime import UTC, datetime

from src.live import collect_market, collect_pilot, preflight
from src.live_phase1 import audit_live_phase1_sources, run_live_phase1
from src.phase2 import run_phase2
from src.phase3 import lock_final_test, run_phase3
from src.phase4 import run_phase4
from src.pipeline import ROOT, run_phase1
from src.settings import LiveSettings
from src.validation.validate_company_map import main as validate_company_map


def main() -> int:
    parser = argparse.ArgumentParser(description="Open-source earnings research pipeline")
    parser.add_argument("command", choices=["validate-company-map", "phase-1", "phase-2", "phase-3",
                                            "phase-4", "demo", "lock-final-test", "live-preflight",
                                            "collect-live-pilot", "collect-live-market", "live-phase-1",
                                            "audit-live-phase-1", "collect-live-sec"])
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default=datetime.now(UTC).date().isoformat())
    args = parser.parse_args()
    if args.command == "validate-company-map":
        return validate_company_map()
    if args.command == "live-preflight":
        result = preflight(LiveSettings.from_environment())
        print(f"READY: {result['market_rows']} market rows")
        return 0
    if args.command == "collect-live-pilot":
        result = collect_pilot(LiveSettings.from_environment(), args.start, args.end)
        print(f"COLLECTED: {len(result['companies'])} pilot companies sha256={result['sha256']}")
        return 0
    if args.command == "collect-live-market":
        settings = LiveSettings.from_environment()
        tickers = ["NET", "MDB", "ESTC", "DDOG", "SHOP", "SPY"]
        data = collect_market(settings, tickers, args.start, args.end)
        print(f"COLLECTED: {len(data)} adjusted daily bars across {data.ticker.nunique()} tickers")
        return 0
    if args.command == "live-phase-1":
        settings = LiveSettings.from_environment()
        checks = run_live_phase1(settings, args.start, ROOT / "data/processed/market_daily_live.parquet")
        for check in checks:
            print(f"{'PASS' if check.passed else 'FAIL'}: {check.name} ({check.detail})")
        return 0 if all(check.passed for check in checks) else 1
    if args.command == "audit-live-phase-1":
        checks = audit_live_phase1_sources("SEC official hosts returned HTTP 403 from execution IP")
        for check in checks:
            print(f"{'PASS' if check.passed else 'FAIL'}: {check.name} ({check.detail})")
        return 0 if all(check.passed for check in checks) else 1
    if args.command == "collect-live-sec":
        from src.live_phase1 import collect_financials
        settings = LiveSettings.from_environment(require_market=False)
        data = collect_financials(settings)
        output = ROOT / "data/processed/financials_live.parquet"
        data.to_parquet(output, index=False)
        print(f"COLLECTED: {len(data)} observed SEC quarters across {data.ticker.nunique()} companies")
        return 0
    if args.command == "phase-1":
        checks = run_phase1()
        for check in checks:
            print(f"PASS: {check.name} ({check.detail})")
        print("DEMO PASS: Phase 1 software (synthetic fixtures; empirical gate not certified)")
        return 0
    if args.command == "phase-2":
        run_phase1()
        checks = run_phase2()
        for check in checks:
            print(f"PASS: {check.name} ({check.detail})")
        print("DEMO PASS: Phase 2 software (synthetic fixtures; empirical gate not certified)")
        return 0
    if args.command == "lock-final-test":
        manifest = lock_final_test()
        print(f"LOCKED: {manifest['row_count']} rows sha256={manifest['sha256']}")
        return 0
    if args.command == "phase-3":
        run_phase1()
        run_phase2()
        checks = run_phase3()
        for check in checks:
            print(f"PASS: {check.name} ({check.detail})")
        print("DEMO PASS: Phase 3 software (synthetic fixtures; empirical gate not certified)")
        return 0
    if args.command in {"phase-4", "demo"}:
        run_phase1()
        run_phase2()
        run_phase3()
        checks = run_phase4()
        for check in checks:
            print(f"PASS: {check.name} ({check.detail})")
        print("DEMO PASS: Phase 4 software (synthetic fixtures; empirical gate not certified)")
        return 0
    raise SystemExit(f"{args.command} is unavailable until the preceding mandatory phase passes")


if __name__ == "__main__":
    raise SystemExit(main())
