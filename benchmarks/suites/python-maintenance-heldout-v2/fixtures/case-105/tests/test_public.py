from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_repeated_code_total():
    assert m["sum_by_code"]([("X", 2), ("Y", 4), ("X", 3)]) == {"X": 5, "Y": 4}
