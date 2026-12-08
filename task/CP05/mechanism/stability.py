from collections import deque
import numpy as np

class StablePlacement:
    def __init__(self, ticks=120, tolerance=.003, require_manipulation=True):
        self.ticks=ticks;self.tolerance=tolerance;self.positions=deque(maxlen=ticks)
        self.grasped=False;self.lifted=False;self.require_manipulation=require_manipulation

    def update(self, position, *, bilateral, elevated, released, supported, correct):
        self.grasped |= bool(bilateral)
        self.lifted |= bool(bilateral and elevated)
        if not (released and supported and correct):
            self.positions.clear()
            return
        pos = np.asarray(position, dtype=float).copy()
        if not np.all(np.isfinite(pos)):
            self.positions.clear()
            return
        if self.positions:
            tol2 = self.tolerance * self.tolerance
            if any(float(np.dot(pos - prev, pos - prev)) > tol2 for prev in self.positions):
                self.positions.clear()
        self.positions.append(pos)

    @property
    def complete(self):
        return bool(len(self.positions) >= self.ticks and (not self.require_manipulation or self.lifted))
