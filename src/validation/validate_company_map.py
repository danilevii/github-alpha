from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {
    "ticker", "name", "cik", "github_orgs", "repositories", "excluded_repositories",
    "npm_packages", "ipo_date", "fiscal_year_end", "mapping_confidence", "evidence_source",
}


def validate(path: Path = ROOT / "configs" / "companies.yaml") -> list[str]:
    companies = yaml.safe_load(path.read_text(encoding="utf-8"))["pilot"]
    errors: list[str] = []
    if len(companies) != 5:
        errors.append(f"expected exactly 5 pilot companies, found {len(companies)}")
    ownership: dict[str, list[tuple[str, date, date | None]]] = {}
    for company in companies:
        missing = REQUIRED - company.keys()
        if missing:
            errors.append(f"{company.get('ticker', '?')}: missing {sorted(missing)}")
        cik = str(company.get("cik", ""))
        if len(cik) != 10 or not cik.isdigit():
            errors.append(f"{company.get('ticker', '?')}: invalid CIK")
        orgs = {str(org).lower() for org in company.get("github_orgs", [])}
        for repo in company.get("repositories", []):
            if "/" not in repo["name"] or repo["name"].split("/", 1)[0].lower() not in orgs:
                errors.append(f"{company['ticker']}: repository outside mapped organizations")
            if not repo.get("ownership_start"):
                errors.append(f"{company['ticker']}: ownership start missing")
                continue
            start = date.fromisoformat(repo["ownership_start"])
            end = date.fromisoformat(repo["ownership_end"]) if repo.get("ownership_end") else None
            ownership.setdefault(repo["name"].lower(), []).append((company["ticker"], start, end))
    for repo, periods in ownership.items():
        for idx, (_, start, end) in enumerate(periods):
            for _, other_start, other_end in periods[idx + 1 :]:
                if (end is None or other_start <= end) and (other_end is None or start <= other_end):
                    errors.append(f"overlapping ownership: {repo}")
    return errors


def main() -> int:
    errors = validate()
    if errors:
        print("FAIL: " + "\nFAIL: ".join(errors))
        return 1
    print("PASS: 5 companies validated")
    print("PASS: no overlapping repository ownership")
    print("PASS: all required fields present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

