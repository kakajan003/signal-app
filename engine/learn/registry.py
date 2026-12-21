"""Candidate registry: every candidate that ever passed walk-forward + FDR,
with its status history. Status flow:
  wf_pass -> (hold-out once) -> shadow -> live -> (rolling miss) -> shadow ...
  wf_pass -> holdout_fail (re-test only after a fully new hold-out window)
  shadow  -> retired (shadow record below break-even / too few signals)"""
import time

from ..store import read_json, write_json


class Registry:
    def __init__(self, path):
        self.path = path
        self.d = read_json(path, None) or {"version": 1, "candidates": {}, "daily": []}

    def get(self, cid):
        return self.d["candidates"].get(cid)

    def upsert(self, cid, entry):
        cur = self.d["candidates"].get(cid, {})
        cur.update(entry)
        self.d["candidates"][cid] = cur
        return cur

    def set_status(self, cid, status, reason, now_ms):
        c = self.d["candidates"][cid]
        if c.get("status") != status:
            c.setdefault("history", []).append({"t": now_ms, "from": c.get("status"), "to": status, "why": reason})
            c["history"] = c["history"][-20:]
            c["status_since"] = now_ms
        c["status"] = status
        c["status_why"] = reason
        return c

    def by_status(self, *st):
        return {k: v for k, v in self.d["candidates"].items() if v.get("status") in st}

    def add_daily(self, row):
        self.d["daily"].append(row)
        self.d["daily"] = self.d["daily"][-120:]

    def save(self):
        self.d["updated"] = int(time.time() * 1000)
        write_json(self.path, self.d, indent=None)
