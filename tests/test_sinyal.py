"""Our sharp-move numbers must equal sinyal.py's hesapla() on the same prices.
The function is copied verbatim from the owner's sinyal.py (importing the file
would need BOT_TOKEN/CHAT_ID)."""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import features as F  # noqa: E402
from tests import synth  # noqa: E402


def hesapla(px, i, N):  # verbatim from sinyal.py
    r5 = lambda j: (px[j] - px[j - 5]) / px[j - 5] * 100
    s5 = math.sqrt(sum(r5(j) ** 2 for j in range(i - N + 1, i + 1)) / N)
    z15 = (px[i] - px[i - 15]) / px[i - 15] * 100 / (s5 * math.sqrt(3))
    z30 = (px[i] - px[i - 30]) / px[i - 30] * 100 / (s5 * math.sqrt(6))
    best = z30 if abs(z30) > abs(z15) else z15
    g = sum(max(r5(i - 5 * k), 0) for k in range(14))
    l = sum(max(-r5(i - 5 * k), 0) for k in range(14))
    rsi = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    return best, rsi


def main():
    raws = synth.make_candles(days=4, seed=5, gaps=False, planted_reversal=0.0)
    M = {c: F.regularize(raws[c]) for c in ["BTC", "ETH"]}
    bad = 0
    for coin in ("BTC", "ETH"):
        C = M[coin]["C"]
        px = [float(x) for x in C]
        idx = np.arange(F.W, len(C), 37)
        X = F.grid_features(coin, {coin: M[coin], "BTC": M["BTC"], "ETH": M["ETH"]}, idx, {}, ["BTC", "ETH"])
        jb = F.NAMES.index("sm_best")
        jr = F.NAMES.index("rsi_5m")
        for k, i in enumerate(idx):
            best, rsi = hesapla(px, int(i), F.N_SIG)
            if abs(best - X[k, jb]) > 1e-9 * max(1, abs(best)) or abs(rsi - X[k, jr]) > 1e-9 * max(1, abs(rsi)):
                bad += 1
                print("mismatch", coin, i, best, X[k, jb], rsi, X[k, jr])
    print(f"sinyal.py parity: {len(idx) * 2} points, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
