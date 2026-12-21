"""One-time (and gap-repair) history download into the data branch.
Resumable: months already complete are skipped. Venues run in parallel
(each venue has its own rate limit)."""
import concurrent.futures as cf
import time

from . import venues
from .store import Store

MIN = 60000
DAY = 86400000


def _have(store, coin, a, b):
    rows = store.load_c1(coin, since_ms=a, include_deltas=False)
    return sum(1 for r in rows if a <= r[0] <= b)


def c1_history(store, coin, venue, sym, days, log=print, chunk_days=10):
    now = int(time.time() * 1000)
    end = (now // MIN) * MIN - MIN
    start = end - days * DAY
    got = 0
    b = end
    while b > start:
        a = max(start, b - chunk_days * DAY)
        if _have(store, coin, a, b) >= 0.9 * (b - a) / MIN:   # already there (gaps allowed for thin coins)
            b = a
            continue
        try:
            rows = venues.candles(venue, sym, a, b)
        except Exception as e:
            log(f"  {coin} {venue}: stop at {time.strftime('%Y-%m-%d', time.gmtime(a / 1000))}: {e}")
            break
        if not rows:
            log(f"  {coin} {venue}: no data before {time.strftime('%Y-%m-%d', time.gmtime(b / 1000))}")
            break
        store.write_c1_bulk(coin, rows)
        got += len(rows)
        b = a
    return got


def run(cfg, sources, data_dir, log=print, coins=None):
    store = Store(data_dir)
    meta = store.meta()
    days = int(cfg["data"]["backfill_days"])
    aux_days = int(cfg["data"].get("aux_backfill_days", 120))
    coins = coins or cfg["coins"]
    by_venue = {}
    for c in coins:
        can = meta.get("canonical", {}).get(c)
        if can:
            by_venue.setdefault(can[0], []).append((c, can[1]))
    report = {"c1": {}, "fund": {}, "aux5": {}, "dvol": {}}

    def venue_job(v):
        for coin, sym in by_venue[v]:
            t0 = time.time()
            n = c1_history(store, coin, v, sym, days, log=log)
            report["c1"][coin] = {"venue": v, "rows": n, "sec": round(time.time() - t0)}
            log(f"{coin}: {n} candles from {v} in {time.time() - t0:.0f}s")

    with cf.ThreadPoolExecutor(max_workers=max(1, len(by_venue))) as ex:
        list(ex.map(venue_job, list(by_venue)))
    now = int(time.time() * 1000)
    end5 = (now // 300000) * 300000 - 300000
    for c in coins:
        pv = meta.get("perp", {}).get(c) or sources["coins"][c]["perp"]
        try:
            rows = venues.funding_history(pv[0], pv[1], now - days * DAY)
            store.write_series(c, "fund", rows, ["T", "rate"])
            report["fund"][c] = len(rows)
        except Exception as e:
            report["fund"][c] = str(e)[:120]
        sp = sources["coins"][c]
        try:
            if sp.get("spot_okx"):
                spot = venues.candles("okx", sp["spot_okx"], end5 - aux_days * DAY, end5, 300000)
            else:
                spot = venues.candles("gate", pv[1], end5 - aux_days * DAY, end5, 300000)
            store.write_c5_bulk("okx_spot:" + c, [[r[0], r[4]] for r in spot])
            sw = venues.perp_candles5(pv[0], pv[1], end5 - aux_days * DAY, end5)
            store.write_c5_bulk("okx_swap:" + c, [[r[0], r[4]] for r in sw])
            report["aux5"][c] = [len(spot), len(sw)]
        except Exception as e:
            report["aux5"][c] = str(e)[:120]
        log(f"{c}: funding {report['fund'][c]}, 5m aux {report['aux5'][c]}")
    try:
        cb = venues.candles("coinbase", "BTC-USD", end5 - aux_days * DAY, end5, 300000)
        store.write_c5_bulk("cb:BTC-USD", [[r[0], r[4]] for r in cb])
        report["aux5"]["cb:BTC-USD"] = len(cb)
    except Exception as e:
        report["aux5"]["cb:BTC-USD"] = str(e)[:120]
    from .store import read_csv_gz, write_csv_gz
    for cur in sources.get("dvol", []):
        try:
            rows = venues.dvol(cur, now - days * DAY, now)
            path = store.p("dvol", cur + ".csv.gz")
            old = {int(r[0]): r for r in read_csv_gz(path)}
            for r in rows:
                old[int(r[0])] = r
            write_csv_gz(path, ["T", "C"], [old[k] for k in sorted(old)])
            report["dvol"][cur] = len(rows)
        except Exception as e:
            report["dvol"][cur] = str(e)[:120]
    meta = store.meta()
    meta["backfill_t"] = now
    for c in coins:
        rows = store.load_c1(c, since_ms=now - 2 * DAY)
        if rows:
            meta.setdefault("last_c1", {})[c] = int(rows[-1][0])
    store.save_meta(meta)
    return report
