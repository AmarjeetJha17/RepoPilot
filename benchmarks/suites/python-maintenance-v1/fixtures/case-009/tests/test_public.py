import runpy

lookup = runpy.run_path("/workspace/src/target.py")["lookup"]


def test_lookup_normalizes_the_requested_key() -> None:
    assert lookup({"room": 5}, " ROOM ") == 5
