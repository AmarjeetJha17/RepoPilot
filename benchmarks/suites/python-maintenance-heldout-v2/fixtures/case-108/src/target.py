def count_values(values):
    return len(values)


def sum_values(values):
    return sum(values)


def summarize_batch(values):
    total = sum_values(values)
    return {"count": count_values(values), "total": total, "mean": total / count_values(values)}
