def safe_int(value: object) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None
