import runpy

transform = runpy.run_path("/workspace/src/target.py")["transform"]


def test_adds_two_values() -> None:
    assert transform(2, 3) == 5
