"""order_sequence - which item goes in which grid slot (looping over a finite list).

    slot(r, c) = r * cols + c'          c' = cols - 1 - c on odd rows when snake is on
    item(r, c) = perm[slot mod n]       perm from: "path" (as given), "name" (by key), "shuffle" (seeded)

Works for negative rows too (Python modulo), so scrolling backwards loops correctly.
"""
import random

from gfx_core import Module, Param, register


@register
class Sequence(Module):
    NAME = "order_sequence"
    KIND = "order"
    PARAMS = {
        "order": Param("path", choices=("path", "name", "shuffle"), doc="sort mode"),
        "seed": Param(1.0, 0, 9999, 1, "shuffle seed"),
        "snake": Param(False, doc="mirror odd rows (boustrophedon)"),
    }

    def __init__(self, n=0, key=None, enabled=True, **params):
        """n: number of items; key(i) -> sort key used by order="name"."""
        super().__init__(enabled=enabled, **params)
        self.n, self.key = n, key
        self._perm, self._perm_for = None, None

    def perm(self):
        state = (self.n, self.order, int(self.seed))
        if state != self._perm_for:
            idx = list(range(self.n))
            if self.order == "name" and self.key:
                idx.sort(key=self.key)
            elif self.order == "shuffle":
                random.Random(int(self.seed)).shuffle(idx)
            self._perm, self._perm_for = idx, state
        return self._perm

    def at(self, r, c, cols):
        if self.snake and r % 2:
            c = cols - 1 - c
        return self.perm()[(r * cols + c) % self.n]
