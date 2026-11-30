def apply_deltas(deltas):
    total = 0
    history = []
    for delta in deltas:
        total += abs(delta)
        history.append(total)
    return history
