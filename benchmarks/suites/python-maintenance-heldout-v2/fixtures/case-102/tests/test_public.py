from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_touching_ranges_are_exclusive():
    assert not m["ranges_overlap"](2, 5, 5, 9)
