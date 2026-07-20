from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.pipeline import ROOT


class ConfigurationError(RuntimeError):
    """Raised when a live run lacks required, compliant configuration."""


@dataclass(frozen=True)
class LiveSettings:
    github_token: str
    sec_user_agent: str
    massive_api_key: str = ""
    market_data_path: Path | None = None
    raw_dir: Path = ROOT / "data/raw/live"

    @classmethod
    def from_environment(cls, env_file: Path = ROOT / ".env.local",
                         require_market: bool = True) -> "LiveSettings":
        local: dict[str, str] = {}
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, raw_value = line.split("=", 1)
                local[name.strip()] = raw_value.strip().strip("\"").strip("'")
        def env_value(name: str) -> str:
            return os.getenv(name, local.get(name, "")).strip()
        token = env_value("GITHUB_TOKEN") or env_value("GH_TOKEN")
        user_agent = env_value("SEC_USER_AGENT")
        massive_key = env_value("MASSIVE_API_KEY")
        market_path = env_value("MARKET_DATA_PATH")
        missing = [name for name, value in {
            "GITHUB_TOKEN": token, "SEC_USER_AGENT": user_agent,
        }.items() if not value]
        if missing:
            raise ConfigurationError("Missing live settings: " + ", ".join(missing))
        if require_market and not massive_key and not market_path:
            raise ConfigurationError("Set MASSIVE_API_KEY or MARKET_DATA_PATH for adjusted prices")
        if "@" not in user_agent or len(user_agent) < 10:
            raise ConfigurationError("SEC_USER_AGENT must contain an application name and contact email")
        # Massive is the selected provider when both values are present.
        path = (Path(market_path).expanduser().resolve()
                if require_market and market_path and not massive_key else None)
        if path is not None and not path.is_file():
            raise ConfigurationError(f"MARKET_DATA_PATH is not a file: {path}")
        return cls(token, user_agent, massive_key, path)
