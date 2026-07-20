from src.features import classify_contributor


def test_employee_external_and_unknown_are_explicit() -> None:
    assert classify_contributor("alice", "a@cloudflare.com", {"cloudflare.com"}) == "employee"
    assert classify_contributor("bob", "b@example.org", {"cloudflare.com"}) == "external"
    assert classify_contributor("mystery", None, {"cloudflare.com"}) == "unknown"

