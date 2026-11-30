def prefix(items: list[int], count: int) -> list[int]:
    return items[: max(count - 1, 0)]
