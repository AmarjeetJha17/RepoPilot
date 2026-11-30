from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_equal_scores_keep_source_order():
    assert m["top_labels"]([("first", 4), ("second", 4)], 2) == ["first", "second"]
