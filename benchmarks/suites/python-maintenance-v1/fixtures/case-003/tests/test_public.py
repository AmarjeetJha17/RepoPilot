import runpy

meets_minimum = runpy.run_path("/workspace/src/target.py")["meets_minimum"]


def test_threshold_is_inclusive() -> None:
    assert meets_minimum(18)
