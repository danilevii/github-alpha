from src.phase3 import lock_final_test


def test_final_manifest_is_deterministic() -> None:
    assert lock_final_test()["sha256"] == lock_final_test()["sha256"]
    assert lock_final_test()["row_count"] == 100

