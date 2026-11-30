class RollingAverage:
    def __init__(self, window: int) -> None:
        self.window = window
        self.values: list[float] = []

    def add(self, value: float) -> float:
        self.values.append(value)
        if len(self.values) > self.window:
            self.values.pop(0)
        return sum(self.values) / self.window
