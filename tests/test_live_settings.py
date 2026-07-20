from pathlib import Path

import pytest

from src.settings import ConfigurationError, LiveSettings


def test_missing_live_settings_fail_loudly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("GITHUB_TOKEN", "SEC_USER_AGENT", "MARKET_DATA_PATH"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigurationError, match="GITHUB_TOKEN"):
        LiveSettings.from_environment(tmp_path / "missing.env")


def test_sec_identity_requires_contact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    market = tmp_path / "market.csv"
    market.write_text("ticker,date,adjusted_close,source,retrieved_at\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("SEC_USER_AGENT", "anonymous")
    monkeypatch.setenv("MARKET_DATA_PATH", str(market))
    with pytest.raises(ConfigurationError, match="contact email"):
        LiveSettings.from_environment()


def test_massive_key_can_replace_market_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("SEC_USER_AGENT", "App contact@example.com")
    monkeypatch.setenv("MASSIVE_API_KEY", "market-key")
    monkeypatch.delenv("MARKET_DATA_PATH", raising=False)
    settings = LiveSettings.from_environment(tmp_path / "missing.env")
    assert settings.massive_api_key == "market-key"
    assert settings.market_data_path is None
