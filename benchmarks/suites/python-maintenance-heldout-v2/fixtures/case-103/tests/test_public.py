from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_empty_tuple_mean():
    assert m["mean_value"](()) == 0.0
