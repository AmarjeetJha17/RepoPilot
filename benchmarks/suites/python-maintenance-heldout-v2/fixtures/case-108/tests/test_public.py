from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_empty_tuple_has_zero_mean():
    assert m["summarize_batch"](()) == {"count": 0, "total": 0, "mean": 0.0}
