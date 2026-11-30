def sum_by_code(rows):
    totals = {}
    for code, amount in rows:
        totals[code] = amount
    return totals
