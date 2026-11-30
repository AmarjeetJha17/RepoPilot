import runpy

average = runpy.run_path("/workspace/src/target.py")["average"]


def test_empty_sequence_has_a_neutral_average() -> None:
    assert average([]) == 0.0
