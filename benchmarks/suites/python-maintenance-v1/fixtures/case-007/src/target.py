def rank_items(items: list[dict[str, int]]) -> list[dict[str, int]]:
    return sorted(items, key=lambda item: item["score"])
