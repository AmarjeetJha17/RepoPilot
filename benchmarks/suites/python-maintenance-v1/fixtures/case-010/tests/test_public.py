import runpy

RollingAverage = runpy.run_path("/workspace/src/target.py")["RollingAverage"]


def test_average_uses_values_seen_so_far() -> None:
    average = RollingAverage(3)
    assert average.add(12.0) == 12.0
