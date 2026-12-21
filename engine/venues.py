"""Exchange adapters (server side). Every function returns plain lists in one
shape, or raises so the caller can try the next source.

candles : [[T_open_ms, O, H, L, C, V_base, TB_base_or_nan], ...] ascending, closed only
book    : {"bids": [[px, sz], ...] best first, "asks": [...]}
trades  : [[ts_ms, px, sz, side]]   side +1 taker buy, -1 taker sell
"""
import math
import re
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

from .net import fetch, HttpError

NAN = float("nan")
MIN = 60000
OKX_HOSTS = ["https://www.okx.com", "https://aws.okx.com", "https://my.okx.com", "https://app.okx.com"]
_okx_host = {"h": None}


def now_ms():
    return int(time.time() * 1000)


def _closed(rows, step=MIN):
    lim = now_ms() - step
    out = {}
    for r in rows:
        if r[0] <= lim and all(math.isfinite(x) for x in r[1:6]):
            out[int(r[0])] = r
    return [out[k] for k in sorted(out)]


# --------------------------------------------------------------------- OKX
def okx(path, key="okx"):
    hosts = [_okx_host["h"]] + OKX_HOSTS if _okx_host["h"] else OKX_HOSTS
    err = None
    for h in dict.fromkeys(hosts):
        try:
            d = fetch(h + path, key=key, retries=1)
            if str(d.get("code")) != "0":
                raise ValueError(f"okx code {d.get('code')} {d.get('msg')}")
            _okx_host["h"] = h
            return d["data"]
        except HttpError as e:
            err = e
            if e.status not in (403, 451, 404, 401):
                break
        except Exception as e:
            err = e
            break
    raise err or ValueError("okx failed")


def _okx_candles(rows):
    out = []
    for k in rows:
        if len(k) > 8 and str(k[8]) == "0":
            continue
        out.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), NAN])
    return out


# --------------------------------------------------------------------- candles
def candles(venue, sym, start_ms, end_ms, step=MIN):
    """closed candles with open time in [start_ms, end_ms]. step 60000 or 300000."""
    rows = []
    if venue == "coinbase":
        g = step // 1000
        a = start_ms // 1000
        while a <= end_ms // 1000:
            b = min(a + 299 * g, end_ms // 1000)
            d = fetch(f"https://api.exchange.coinbase.com/products/{sym}/candles?granularity={g}&start={a}&end={b}",
                      key="coinbase:candles")
            if not isinstance(d, list):
                raise ValueError("coinbase format")
            for t, lo, hi, op, cl, v in d:
                rows.append([int(t) * 1000, float(op), float(hi), float(lo), float(cl), float(v), NAN])
            a = b + g
    elif venue == "okx":
        bar = "1m" if step == MIN else "5m"
        after = end_ms + step
        recent_cut = now_ms() - 1400 * step
        while True:
            path = "/api/v5/market/candles" if after > recent_cut + 300 * step else "/api/v5/market/history-candles"
            lim = 300 if path.endswith("/candles") else 100
            d = okx(f"{path}?instId={sym}&bar={bar}&limit={lim}&after={after}", key="okx:candles")
            if not d:
                break
            rows += _okx_candles(d)
            oldest = int(d[-1][0])
            if oldest <= start_ms:
                break
            after = oldest
    elif venue == "kraken":
        iv = step // MIN
        d = fetch(f"https://api.kraken.com/0/public/OHLC?pair={sym}&interval={iv}&since={start_ms // 1000 - 1}",
                  key="kraken:candles")
        if d.get("error"):
            raise ValueError(str(d["error"]))
        k = [x for x in d["result"] if x != "last"][0]
        for r in d["result"][k]:
            rows.append([int(r[0]) * 1000, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[6]), NAN])
    elif venue == "gate":
        iv = "1m" if step == MIN else "5m"
        a = start_ms // 1000
        while a <= end_ms // 1000:
            b = min(a + 999 * step // 1000, end_ms // 1000)
            d = fetch(f"https://api.gateio.ws/api/v4/spot/candlesticks?currency_pair={sym}&interval={iv}&from={a}&to={b}",
                      key="gate:candles")
            if not isinstance(d, list):
                raise ValueError("gate format")
            for r in d:
                if len(r) > 7 and str(r[7]).lower() == "false":
                    continue
                v = float(r[6]) if len(r) > 6 else NAN
                rows.append([int(r[0]) * 1000, float(r[5]), float(r[3]), float(r[4]), float(r[2]), v, NAN])
            a = b + step // 1000
    elif venue == "hyperliquid":
        iv = "1m" if step == MIN else "5m"
        d = fetch("https://api.hyperliquid.xyz/info", key="hyperliquid:candles", method="POST",
                  body={"type": "candleSnapshot", "req": {"coin": sym, "interval": iv, "startTime": int(start_ms),
                                                          "endTime": int(end_ms + step - 1)}})
        for r in d:
            rows.append([int(r["t"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["v"]), NAN])
    elif venue == "bitfinex":
        tf = "1m" if step == MIN else "5m"
        a = start_ms
        while a <= end_ms:
            b = min(a + 9999 * step, end_ms)
            d = fetch(f"https://api-pub.bitfinex.com/v2/candles/trade:{tf}:{sym}/hist?limit=10000&start={a}&end={b}&sort=1",
                      key="bitfinex:candles")
            for r in d:
                rows.append([int(r[0]), float(r[1]), float(r[3]), float(r[4]), float(r[2]), float(r[5]), NAN])
            if not d:
                break
            a = int(d[-1][0]) + step
    elif venue == "kucoin":
        typ = "1min" if step == MIN else "5min"
        a = start_ms // 1000
        while a <= end_ms // 1000:
            b = min(a + 1499 * step // 1000, end_ms // 1000 + 1)
            d = fetch(f"https://api.kucoin.com/api/v1/market/candles?type={typ}&symbol={sym}&startAt={a}&endAt={b}",
                      key="kucoin:candles")
            if str(d.get("code")) != "200000":
                raise ValueError("kucoin " + str(d.get("msg")))
            for r in d["data"]:
                rows.append([int(r[0]) * 1000, float(r[1]), float(r[3]), float(r[4]), float(r[2]), float(r[5]), NAN])
            a = b + step // 1000
    elif venue in ("mexc", "binance"):
        base = "https://api.mexc.com" if venue == "mexc" else "https://data-api.binance.vision"
        iv = "1m" if step == MIN else "5m"
        a = start_ms
        while a <= end_ms:
            d = fetch(f"{base}/api/v3/klines?symbol={sym}&interval={iv}&startTime={a}&endTime={end_ms}&limit=1000",
                      key=f"{venue}:candles")
            if not isinstance(d, list) or not d:
                break
            for r in d:
                tb = float(r[9]) if venue == "binance" and len(r) > 9 else NAN
                rows.append([int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), tb])
            a = int(d[-1][0]) + step
            if len(d) < 1000:
                break
    else:
        raise ValueError("unknown venue " + venue)
    rows = [r for r in rows if start_ms <= r[0] <= end_ms]
    return _closed(rows, step)


# --------------------------------------------------------------------- book
def book(venue, sym):
    if venue == "coinbase":
        d = fetch(f"https://api.exchange.coinbase.com/products/{sym}/book?level=2", key="coinbase:book")
        b, a = d["bids"], d["asks"]
    elif venue == "okx":
        d = okx(f"/api/v5/market/books?instId={sym}&sz=100", key="okx:book")[0]
        b, a = d["bids"], d["asks"]
    elif venue == "kraken":
        d = fetch(f"https://api.kraken.com/0/public/Depth?pair={sym}&count=100", key="kraken:book")
        if d.get("error"):
            raise ValueError(str(d["error"]))
        r = list(d["result"].values())[0]
        b, a = r["bids"], r["asks"]
    elif venue == "gate":
        d = fetch(f"https://api.gateio.ws/api/v4/spot/order_book?currency_pair={sym}&limit=100", key="gate:book")
        b, a = d["bids"], d["asks"]
    elif venue == "hyperliquid":
        d = fetch("https://api.hyperliquid.xyz/info", key="hyperliquid:book", method="POST",
                  body={"type": "l2Book", "coin": sym})
        b = [[x["px"], x["sz"]] for x in d["levels"][0]]
        a = [[x["px"], x["sz"]] for x in d["levels"][1]]
    elif venue == "bitfinex":
        d = fetch(f"https://api-pub.bitfinex.com/v2/book/{sym}/P0?len=100", key="bitfinex:book")
        b = [[x[0], x[2]] for x in d if x[2] > 0]
        a = [[x[0], -x[2]] for x in d if x[2] < 0]
    elif venue == "kucoin":
        d = fetch(f"https://api.kucoin.com/api/v1/market/orderbook/level2_100?symbol={sym}", key="kucoin:book")["data"]
        b, a = d["bids"], d["asks"]
    elif venue in ("mexc", "binance"):
        base = "https://api.mexc.com" if venue == "mexc" else "https://data-api.binance.vision"
        d = fetch(f"{base}/api/v3/depth?symbol={sym}&limit=100", key=f"{venue}:book")
        b, a = d["bids"], d["asks"]
    else:
        raise ValueError("unknown venue " + venue)
    bids = [[float(x[0]), float(x[1])] for x in b]
    asks = [[float(x[0]), float(x[1])] for x in a]
    bids.sort(key=lambda x: -x[0])
    asks.sort(key=lambda x: x[0])
    if not bids or not asks:
        raise ValueError("empty book")
    return {"bids": bids, "asks": asks}


def _iso_ms(s):
    from datetime import datetime
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, tail = s.split(".", 1)
        frac = re.match(r"\d+", tail).group(0)
        tz = tail[len(frac):]
        s = head + "." + frac[:6].ljust(6, "0") + tz
    return int(datetime.fromisoformat(s).timestamp() * 1000)


def trades(venue, sym):
    out = []
    if venue == "coinbase":
        d = fetch(f"https://api.exchange.coinbase.com/products/{sym}/trades?limit=1000", key="coinbase:trades")
        for x in d:   # 'side' is the maker side
            out.append([_iso_ms(x["time"]), float(x["price"]), float(x["size"]), -1 if x["side"] == "buy" else 1])
    elif venue == "okx":
        for x in okx(f"/api/v5/market/trades?instId={sym}&limit=500", key="okx:trades"):
            out.append([int(x["ts"]), float(x["px"]), float(x["sz"]), 1 if x["side"] == "buy" else -1])
    elif venue == "kraken":
        d = fetch(f"https://api.kraken.com/0/public/Trades?pair={sym}&count=1000", key="kraken:trades")
        if d.get("error"):
            raise ValueError(str(d["error"]))
        k = [x for x in d["result"] if x != "last"][0]
        for x in d["result"][k]:
            out.append([int(float(x[2]) * 1000), float(x[0]), float(x[1]), 1 if x[3] == "b" else -1])
    elif venue == "gate":
        for x in fetch(f"https://api.gateio.ws/api/v4/spot/trades?currency_pair={sym}&limit=500", key="gate:trades"):
            out.append([int(float(x["create_time_ms"])), float(x["price"]), float(x["amount"]), 1 if x["side"] == "buy" else -1])
    elif venue == "hyperliquid":
        d = fetch("https://api.hyperliquid.xyz/info", key="hyperliquid:trades", method="POST",
                  body={"type": "recentTrades", "coin": sym})
        for x in d:
            out.append([int(x["time"]), float(x["px"]), float(x["sz"]), 1 if x["side"] == "B" else -1])
    elif venue == "bitfinex":
        for x in fetch(f"https://api-pub.bitfinex.com/v2/trades/{sym}/hist?limit=1000", key="bitfinex:trades"):
            out.append([int(x[1]), float(x[3]), abs(float(x[2])), 1 if x[2] > 0 else -1])
    elif venue == "kucoin":
        for x in fetch(f"https://api.kucoin.com/api/v1/market/histories?symbol={sym}", key="kucoin:trades")["data"]:
            out.append([int(x["time"]) // 1000000, float(x["price"]), float(x["size"]), 1 if x["side"] == "buy" else -1])
    elif venue in ("mexc", "binance"):
        base = "https://api.mexc.com" if venue == "mexc" else "https://data-api.binance.vision"
        for x in fetch(f"{base}/api/v3/trades?symbol={sym}&limit=1000", key=f"{venue}:trades"):
            out.append([int(x["time"]), float(x["price"]), float(x["qty"]), -1 if x["isBuyerMaker"] else 1])
    else:
        raise ValueError("unknown venue " + venue)
    if not out:
        raise ValueError("no trades")
    return out


# --------------------------------------------------------------------- perps
def perp_bundle(venue, inst, fam, ccy, ctval, since_ms=None):
    """Everything derivative-related for one coin. Missing parts are left out
    (each part is tried on its own)."""
    out = {"venue": venue, "errors": {}}

    def part(name, fn):
        try:
            out[name] = fn()
        except Exception as e:  # keep going, record why
            out["errors"][name] = str(e)[:160]

    if venue == "okx":
        part("fund_live", lambda: float(okx(f"/api/v5/public/funding-rate?instId={inst}", "okx:funding")[0]["fundingRate"]))
        part("fund_hist", lambda: sorted([int(x["fundingTime"]), float(x["realizedRate"] or x["fundingRate"])]
                                         for x in okx(f"/api/v5/public/funding-rate-history?instId={inst}&limit=20", "okx:funding")))
        part("oi", lambda: float(okx(f"/api/v5/public/open-interest?instType=SWAP&instId={inst}", "okx:oi")[0]["oiCcy"]))
        part("oi_hist", lambda: sorted([int(x[0]) + 300000, float(x[2])]
                                       for x in okx(f"/api/v5/rubik/stat/contracts/open-interest-history?instId={inst}&period=5m&limit=48", "okx:rubik")))
        part("ls_acct", lambda: sorted([int(x[0]) + 300000, float(x[1])]
                                       for x in okx(f"/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy={ccy}&period=5m", "okx:rubik")))
        part("ls_top", lambda: sorted([int(x[0]) + 300000, float(x[1])]
                                      for x in okx(f"/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader?instId={inst}&period=5m", "okx:rubik")))
        part("taker", lambda: sorted([int(x[0]), float(x[2]), float(x[1])]
                                     for x in okx(f"/api/v5/rubik/stat/taker-volume?ccy={ccy}&instType=CONTRACTS&period=5m", "okx:rubik")))

        def _liq():
            ev = []
            d = okx(f"/api/v5/public/liquidation-orders?instType=SWAP&instFamily={fam}&state=filled&limit=100", "okx:liq")
            for blk in d:
                for x in blk.get("details", []):
                    sz = float(x["sz"]) * float(ctval)
                    px = float(x["bkPx"])
                    side = -1 if x.get("side") == "sell" else 1     # forced sell = long liquidated
                    ev.append([int(x["ts"]), side, sz * px])
            ev.sort()
            return ev
        part("liq", _liq)
        part("mark", lambda: float(okx(f"/api/v5/public/mark-price?instType=SWAP&instId={inst}", "okx:mark")[0]["markPx"]))
        part("index", lambda: float(okx(f"/api/v5/market/index-tickers?instId={fam}", "okx:mark")[0]["idxPx"]))
    elif venue == "gate":
        g = "https://api.gateio.ws/api/v4/futures/usdt"
        def _contract():
            return fetch(f"{g}/contracts/{inst}", key="gate:futures")
        part("_c", _contract)
        c = out.pop("_c", None)
        if c:
            out["fund_live"] = float(c.get("funding_rate", NAN))
            out["mark"] = float(c.get("mark_price", NAN))
            out["index"] = float(c.get("index_price", NAN))
        part("fund_hist", lambda: sorted([int(x["t"]) * 1000, float(x["r"])]
                                         for x in fetch(f"{g}/funding_rate?contract={inst}&limit=20", key="gate:futures")))

        def _stats():
            return fetch(f"{g}/contract_stats?contract={inst}&interval=5m&limit=48", key="gate:stats")
        part("_s", _stats)
        st = out.pop("_s", None)
        if st:
            st = sorted(st, key=lambda x: int(x["time"]))
            avail = lambda x: int(x["time"]) * 1000 + 300000
            out["oi_hist"] = [[avail(x), float(x.get("open_interest", NAN))] for x in st]
            out["oi"] = out["oi_hist"][-1][1] if out["oi_hist"] else NAN
            out["ls_acct"] = [[avail(x), float(x.get("lsr_account", NAN))] for x in st]
            out["ls_top"] = [[avail(x), float(x.get("top_lsr_account", NAN))] for x in st if "top_lsr_account" in x]
            if st and "long_taker_size" in st[0]:
                out["taker"] = [[int(x["time"]) * 1000, float(x["long_taker_size"]), float(x["short_taker_size"])] for x in st]
            ev = []
            for x in st:   # 5-minute buckets used as liquidation events (documented)
                if float(x.get("long_liq_usd", 0) or 0) > 0:
                    ev.append([avail(x) - 1, -1, float(x["long_liq_usd"])])
                if float(x.get("short_liq_usd", 0) or 0) > 0:
                    ev.append([avail(x) - 1, 1, float(x["short_liq_usd"])])
            out["liq"] = sorted(ev)
            out["liq_bucketed"] = True
    elif venue == "hyperliquid":
        def _ctx():
            d = fetch("https://api.hyperliquid.xyz/info", key="hyperliquid:ctx", method="POST", body={"type": "metaAndAssetCtxs"})
            names = [u["name"] for u in d[0]["universe"]]
            return d[1][names.index(inst)]
        part("_c", _ctx)
        c = out.pop("_c", None)
        if c:
            out["fund_live"] = float(c["funding"])
            out["oi"] = float(c["openInterest"])
            out["mark"] = float(c["markPx"])
            out["index"] = float(c["oraclePx"])
        part("fund_hist", lambda: sorted([int(x["time"]), float(x["fundingRate"])] for x in fetch(
            "https://api.hyperliquid.xyz/info", key="hyperliquid:funding", method="POST",
            body={"type": "fundingHistory", "coin": inst, "startTime": now_ms() - 2 * 86400000})))
    else:
        raise ValueError("no perp adapter " + venue)
    return out


def funding_history(venue, inst, start_ms):
    """settled funding back to start_ms (backfill)."""
    rows = []
    if venue == "okx":
        after = ""
        for _ in range(60):
            d = okx(f"/api/v5/public/funding-rate-history?instId={inst}&limit=100" + (f"&after={after}" if after else ""), "okx:funding")
            if not d:
                break
            rows += [[int(x["fundingTime"]), float(x["realizedRate"] or x["fundingRate"])] for x in d]
            after = d[-1]["fundingTime"]
            if int(after) <= start_ms:
                break
    elif venue == "gate":
        d = fetch(f"https://api.gateio.ws/api/v4/futures/usdt/funding_rate?contract={inst}&limit=1000", key="gate:futures")
        rows = [[int(x["t"]) * 1000, float(x["r"])] for x in d]
    elif venue == "hyperliquid":
        a = start_ms
        while a < now_ms():
            d = fetch("https://api.hyperliquid.xyz/info", key="hyperliquid:funding", method="POST",
                      body={"type": "fundingHistory", "coin": inst, "startTime": int(a)})
            if not d:
                break
            rows += [[int(x["time"]), float(x["fundingRate"])] for x in d]
            if int(d[-1]["time"]) <= a:
                break
            a = int(d[-1]["time"]) + 1
            if len(d) < 400:
                break
    return sorted({r[0]: r for r in rows if r[0] >= start_ms}.values())


def perp_candles5(venue, inst, start_ms, end_ms):
    if venue == "okx":
        return candles("okx", inst, start_ms, end_ms, step=300000)
    if venue == "gate":
        rows = []
        a = start_ms // 1000
        while a <= end_ms // 1000:
            b = min(a + 1999 * 300, end_ms // 1000)
            d = fetch(f"https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={inst}&interval=5m&from={a}&to={b}",
                      key="gate:futures")
            for x in d:
                rows.append([int(x["t"]) * 1000, float(x["o"]), float(x["h"]), float(x["l"]), float(x["c"]), float(x.get("v", 0) or 0), NAN])
            a = b + 300
        return _closed(rows, 300000)
    raise ValueError("no perp candles " + venue)


# --------------------------------------------------------------------- DVOL
def dvol(cur, start_ms, end_ms):
    rows = []
    a = start_ms
    while a < end_ms:
        b = min(end_ms, a + 900 * 3600000)
        d = fetch(f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={cur}"
                  f"&start_timestamp={a}&end_timestamp={b}&resolution=3600", key="deribit:dvol")
        for r in d["result"]["data"]:
            rows.append([int(r[0]), float(r[4])])
        a = b
    lim = now_ms() - 3600000
    return sorted({r[0]: r for r in rows if r[0] <= lim}.values())


# --------------------------------------------------------------------- news
def news():
    """[[ts_ms, title, source, url]] newest first; tries several feeds."""
    items = []
    errors = {}
    try:
        d = fetch("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", key="news:cryptocompare")
        for x in d.get("Data", []):
            items.append([int(x["published_on"]) * 1000, x["title"], (x.get("source_info") or {}).get("name") or x.get("source", ""), x.get("url", "")])
    except Exception as e:
        errors["cryptocompare"] = str(e)[:120]
    try:
        d = fetch("https://data-api.coindesk.com/news/v1/article/list?lang=EN&limit=50", key="news:coindesk")
        for x in d.get("Data", []):
            items.append([int(x["PUBLISHED_ON"]) * 1000, x["TITLE"], (x.get("SOURCE_DATA") or {}).get("NAME", "CoinDesk"), x.get("URL", "")])
    except Exception as e:
        errors["coindesk"] = str(e)[:120]
    for feed in ("https://cointelegraph.com/rss", "https://www.coindesk.com/arc/outboundfeeds/rss/",
                 "https://decrypt.co/feed", "https://www.theblock.co/rss.xml"):
        try:
            txt = fetch(feed, key="news:rss", raw=True, retries=1)
            root = ET.fromstring(txt.encode("utf-8"))
            for it in root.iter("item"):
                title = (it.findtext("title") or "").strip()
                pd = it.findtext("pubDate")
                if not title or not pd:
                    continue
                items.append([int(parsedate_to_datetime(pd).timestamp() * 1000), title,
                              feed.split("/")[2], (it.findtext("link") or "").strip()])
        except Exception as e:
            errors[feed.split("/")[2]] = str(e)[:120]
    seen = set()
    out = []
    for it in sorted(items, key=lambda x: -x[0]):
        k = re.sub(r"\W+", " ", it[1].lower()).strip()[:90]
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out, errors


def macro_live():
    """US high-impact events (CPI, NFP, FOMC) of the current week, ms timestamps."""
    from datetime import datetime
    d = fetch("https://nfs.faireconomy.media/ff_calendar_thisweek.json", key="calendar:ff")
    out = []
    for x in d:
        if x.get("country") != "USD" or x.get("impact") != "High":
            continue
        t = x.get("title", "")
        if re.search(r"CPI|Non-Farm|Nonfarm|NFP|FOMC|Federal Funds|Fed Chair", t, re.I):
            out.append([int(datetime.fromisoformat(x["date"]).timestamp() * 1000), t])
    return out
