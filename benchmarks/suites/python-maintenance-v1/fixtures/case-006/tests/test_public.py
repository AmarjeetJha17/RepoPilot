import runpy

count_values = runpy.run_path("/workspace/src/target.py")["count_values"]


def test_counts_repeated_values() -> None:
    assert count_values(["a", "b", "a"]) == {"a": 2, "b": 1}
