"""Data health warnings (owner, 2026-11-30). Nothing here trades; it only says when the data
the brain reads looks broken, on the web Notifications page.

  sources  a signal source that was non-zero for EVERY symbol on the previous candle and is
           exactly 0 for every symbol now (e.g. crypto crowd/top/OI all 0 on 2026-11-16 at
           19:00) -> its feed most likely failed. Only sources with a non-zero weight matter.
  candles  the newest stored candle of a symbol is 3+ candles old while the market is open
           (3, not 2: grain markets close for hours each day).
"""
from .notifier import notify

EVERY_SEC = 6 * 3600          # the same warning at most every 6 hours


def dropped_sources(st, sigs: dict, symbols, weights: dict) -> list[str]:
    """Sources that went from non-zero everywhere to zero everywhere. Remembers this candle."""
    if not sigs or set(sigs) != set(symbols):
        return []                                    # judge only when every symbol has the new candle
    names = list(next(iter(sigs.values()))["parts"])
    zero = {k for k in names if all(s["parts"].get(k, 0) == 0 for s in sigs.values())}
    nonzero = {k for k in names if all(s["parts"].get(k, 0) != 0 for s in sigs.values())}
    before = set(st.get("health:nonzero") or [])
    st.set("health:nonzero", sorted(nonzero))
    return sorted(k for k in zero & before if weights.get(f"w_{k}", 1.0) != 0)


def warn_sources(st, sigs: dict, symbols, weights: dict) -> None:
    for k in dropped_sources(st, sigs, symbols, weights):
        notify(f"⚠️ DATA CHECK: the '{k}' source is 0 for every symbol on this candle (it was not on the "
               f"previous one). Its data feed probably failed; the bot keeps trading without it.",
               key=f"health:{k}", every_sec=EVERY_SEC)


def warn_stale(symbol: str, last_ts: int, now_bar: int, bar_ms: int) -> None:
    behind = (now_bar - last_ts) // bar_ms
    if behind >= 3:
        notify(f"⚠️ DATA CHECK: {symbol} candles are {behind} candles behind. The data source may be "
               f"down; no new decisions for it until candles arrive.", key=f"stale:{symbol}", every_sec=EVERY_SEC)
