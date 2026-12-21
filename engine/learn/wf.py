"""Walk-forward splits with purge + embargo, and the final hold-out."""
import numpy as np

DAY = 86400000


class Split:
    def __init__(self, t, h_min, cfg):
        """t: sorted decision times (ms) of usable rows for one coin x horizon."""
        wf = cfg["walkforward"]
        pr = cfg["promotion"]
        self.h_ms = h_min * 60000
        self.embargo = max(int(wf["embargo_min"]), h_min) * 60000
        self.t = t
        self.ok = False
        if len(t) < 100:
            self.reason = "veri yok"
            return
        t0, t1 = int(t[0]), int(t[-1])
        span = t1 - t0
        self.hold_start = int(t0 + (1 - pr["holdout_frac"]) * span)
        self.min_train = int(wf["min_train_days"]) * DAY
        self.test_len = int(wf["test_days"]) * DAY
        first_test = t0 + self.min_train + self.embargo
        if self.hold_start - first_test < 2 * self.test_len:
            self.reason = (f"yetersiz geçmiş ({span / DAY:.0f} gün; en az "
                           f"{(self.min_train + 2 * self.test_len) / DAY / (1 - pr['holdout_frac']):.0f} gün gerekli)")
            return
        self.folds = []
        s = first_test
        while s < self.hold_start - self.embargo:
            e = min(s + self.test_len, self.hold_start - self.embargo)
            self.folds.append((s, e))
            s = e
        self.ok = True
        self.reason = ""

    def train_mask(self, test_start):
        """rows whose label is fully known before test_start - embargo (purge)."""
        return self.t + self.h_ms <= test_start - self.embargo

    def test_mask(self, s, e):
        return (self.t >= s) & (self.t < e)

    def oos_mask(self):
        return (self.t >= self.folds[0][0]) & (self.t < self.folds[-1][1])

    def holdout_mask(self):
        return self.t >= self.hold_start

    def holdout_train_mask(self):
        return self.t + self.h_ms <= self.hold_start - self.embargo

    def discovery_mask(self):
        return self.train_mask(self.folds[0][0])

    def blocks(self, n=4):
        a, b = self.folds[0][0], self.folds[-1][1]
        edges = np.linspace(a, b, n + 1)
        return edges
