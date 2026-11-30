from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_whitespace_retry_limit_uses_default():
    assert m["retry_limit"]("\t") == 3
