"""Frozen oracle: labels stay hidden and are revealed one query at a time."""
import numpy as np


class Oracle:
    def __init__(self, y, c, c_max):
        self._y = np.asarray(y, dtype=float)      # target (hidden)
        self._c = np.asarray(c, dtype=float)      # constraint value (hidden)
        self._c_max = c_max
        self.queried = []                         # indices revealed so far, in order

    @property
    def n(self):
        return len(self._y)

    def query(self, i):
        """Reveal target and constraint for candidate i. Each call costs one query."""
        i = int(i)
        if i in self.queried:
            raise ValueError(f"candidate {i} already queried")
        self.queried.append(i)
        return self._y[i], self._c[i], bool(self._c[i] <= self._c_max)

    def reveal_all_for_scoring(self):
        """Used ONLY after a campaign ends, to score hits. Never call inside the loop."""
        return self._y.copy(), self._c.copy()
