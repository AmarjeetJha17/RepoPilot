from runpy import run_path

m = run_path("/workspace/src/target.py")


def test_partial_page_is_counted():
    assert m["page_count"](16, 5) == 4
