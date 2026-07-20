from src.features import classify_contributor, is_bot


def test_explicit_bot_rules() -> None:
    assert is_bot("dependabot[bot]")
    assert is_bot("renovate-helper")
    assert classify_contributor("github-actions", None, set()) == "bot"
    assert not is_bot("robotics-researcher")

