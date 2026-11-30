import runpy

safe_int = runpy.run_path("/workspace/src/target.py")["safe_int"]


def test_unconvertible_object_returns_none() -> None:
    assert safe_int(None) is None
