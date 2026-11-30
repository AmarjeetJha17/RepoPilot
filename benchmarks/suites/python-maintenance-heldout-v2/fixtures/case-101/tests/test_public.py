from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_internal_runs_are_collapsed():
    assert m["normalize_label"]("West\tPort") == "West Port"
