import runpy

prefix = runpy.run_path("/workspace/src/target.py")["prefix"]


def test_returns_requested_number_of_items() -> None:
    assert prefix([1, 2, 3, 4], 3) == [1, 2, 3]
