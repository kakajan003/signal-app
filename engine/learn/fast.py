"""Hot loop: pick non-overlapping signals (one bet at a time, cooldown = horizon).
Compiled C via ctypes when gcc exists (GitHub runners have it), else Python."""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

_SRC = r"""
#include <stdint.h>
/* times: sorted int64 ms of candidate signals; keep those >= last_taken + gap */
int greedy(const int64_t* times, int n, int64_t gap, int32_t* out) {
    int k = 0; int64_t last = INT64_MIN / 2;
    for (int i = 0; i < n; i++) {
        if (times[i] >= last + gap) { out[k++] = i; last = times[i]; }
    }
    return k;
}
"""
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    try:
        h = hashlib.sha1(_SRC.encode()).hexdigest()[:10]
        d = os.path.join(tempfile.gettempdir(), "kakacan_fast")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"greedy_{h}.so")
        if not os.path.exists(so):
            c = os.path.join(d, f"greedy_{h}.c")
            with open(c, "w") as f:
                f.write(_SRC)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, c], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lib = ctypes.CDLL(so)
        lib.greedy.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int64,
                               ctypes.POINTER(ctypes.c_int32)]
        lib.greedy.restype = ctypes.c_int
        _lib = lib
    except Exception:
        _lib = False
    return _lib


def greedy(times, gap_ms):
    """indices (into times) of the selected non-overlapping signals."""
    times = np.ascontiguousarray(times, dtype=np.int64)
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    lib = _load()
    if lib:
        out = np.empty(n, dtype=np.int32)
        k = lib.greedy(times.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), n, int(gap_ms),
                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        return out[:k].astype(np.int64)
    sel = []
    last = -(1 << 62)
    for i, t in enumerate(times.tolist()):
        if t >= last + gap_ms:
            sel.append(i)
            last = t
    return np.array(sel, dtype=np.int64)
