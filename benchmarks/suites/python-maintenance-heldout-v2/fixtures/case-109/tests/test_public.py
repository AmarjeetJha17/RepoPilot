from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_negative_delta_changes_running_total():
    assert m["apply_deltas"]([3, -5]) == [3, -2]
