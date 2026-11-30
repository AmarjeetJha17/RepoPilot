import runpy

rank_items = runpy.run_path("/workspace/src/target.py")["rank_items"]


def test_higher_score_comes_first() -> None:
    items = [{"id": 1, "score": 2}, {"id": 2, "score": 9}]
    assert rank_items(items) == [items[1], items[0]]
