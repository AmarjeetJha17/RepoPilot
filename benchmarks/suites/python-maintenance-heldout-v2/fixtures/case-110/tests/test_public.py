from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_decimal_half_cent_rounds_away():
    assert m["decimal_to_cents"]("3.225") == 323
