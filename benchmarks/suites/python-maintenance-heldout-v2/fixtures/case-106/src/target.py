def top_labels(scores, limit):
    return [
        label
        for label, score in sorted(scores, key=lambda item: (item[1], item[0]), reverse=True)[
            :limit
        ]
    ]
