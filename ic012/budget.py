"""Session budget: stop before a unit of work that would exceed the cap."""
import time


class BudgetStop(Exception):
    pass


class Budget:
    def __init__(self, cap_s, t0=None, clock=time.time):
        self.cap_s, self.clock = float(cap_s), clock
        self.t0 = clock() if t0 is None else t0
        self.est = {}
        self.stopped_at = None

    def elapsed(self):
        return self.clock() - self.t0

    def record(self, unit, seconds):
        self.est[unit] = max(self.est.get(unit, 0.0), float(seconds))

    def check(self, unit):
        """Raise BudgetStop if elapsed + the longest observed duration of this unit exceeds the cap."""
        if self.elapsed() + self.est.get(unit, 0.0) > self.cap_s:
            self.stopped_at = unit
            raise BudgetStop(f"budget stop before {unit}: elapsed {self.elapsed():.0f}s of {self.cap_s:.0f}s")
