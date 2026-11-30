import runpy

normalize_name = runpy.run_path("/workspace/src/target.py")["normalize_name"]


def test_trims_and_collapses_whitespace() -> None:
    assert normalize_name("  Ada   Lovelace ") == "ada lovelace"
