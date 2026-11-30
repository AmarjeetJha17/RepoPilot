def normalize_key(value: str) -> str:
    return value.strip().lower()


def lookup(values: dict[str, int], key: str) -> int | None:
    return values.get(key)
