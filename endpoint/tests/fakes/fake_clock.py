class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, start: float = 1000.0):
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s
