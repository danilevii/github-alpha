from src.phase2 import generate_research_panel
from src.phase3 import placebo_tests


def test_real_fixture_signal_beats_mandatory_nonsense() -> None:
    results = placebo_tests(generate_research_panel().query("fiscal_year < 2025")).set_index("test")
    real = results.loc["real_inputs", "mae"]
    assert all(real < results.loc[name, "mae"] for name in
               ["random_company_mapping", "permuted_targets", "future_to_past"])

