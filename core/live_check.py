"""Stop rule for demo/live: does the bot trade as well as its backtest promised?

After at least MIN_TRADES closed trades with the current settings, the live
average R is compared with the vault's. If it is clearly worse (more than two
standard errors below) AND losing, the person's account is paused and told
why: either the market changed or the backtest was too optimistic. A human
looks before it trades again (/resume).
"""
import json

import numpy as np

from .context import mkt

MIN_TRADES = 30
Z = 2.0


def expected_avg_r() -> float | None:
    path = mkt().params_path
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    v = (data.get("metrics") or {}).get("vault") or {}
    return float(v["avg_r"]) if "avg_r" in v else None


def verdict(live_rs: list, expected: float | None) -> str | None:
    """A message if the live results are clearly worse than expected, else None."""
    if expected is None or len(live_rs) < MIN_TRADES:
        return None
    a = np.asarray(live_rs, dtype=float)
    se = a.std(ddof=1) / np.sqrt(len(a))
    if a.mean() < 0 and a.mean() < expected - Z * se:
        return (f"🛑 Paused: the last {len(a)} trades averaged {a.mean():+.2f}R, the backtest expected "
                f"{expected:+.2f}R (clearly worse, not just bad luck). The market may have changed or the "
                f"backtest was too optimistic. Check it, then /resume.")
    return None


def since_settings_changed() -> int:
    """Only trades opened with the current settings count (a pattern-edge refresh is not a change)."""
    from .strategy import settings_since
    return settings_since()


# ---- the honest test (owner, 2026-11-30) ----
# The vault was looked at by every daily search for weeks, so it is no longer unseen data and
# backtest numbers come out too good. From FORWARD_FROM only trades the bot really made count:
# each was decided before its result existed, so no search can have fitted it.
FORWARD_FROM = "2026-12-01"
FORWARD_MIN = 30


def forward_ms() -> int:
    from datetime import datetime, timezone
    return int(datetime.strptime(FORWARD_FROM, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def forward(rs: list, promised: float | None) -> dict:
    """Real trades since FORWARD_FROM vs what the backtest promised per trade (avg R)."""
    a = np.asarray([r for r in rs if r is not None], dtype=float)
    out = {"since": FORWARD_FROM, "n": int(len(a)), "promised": promised}
    if len(a) < 2:
        out["verdict"] = f"⏳ {len(a)}/{FORWARD_MIN} арилжаа — эрт байна"
        return out
    m, se = float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))
    lo, hi = m - 1.96 * se, m + 1.96 * se
    out.update(avg=round(m, 3), lo=round(lo, 3), hi=round(hi, 3), t=round(m / se, 2) if se else None,
               total=round(float(a.sum()), 2), win=round(float((a > 0).mean()), 3))
    if len(a) < FORWARD_MIN:
        out["verdict"] = f"⏳ {len(a)}/{FORWARD_MIN} арилжаа — дүгнэхэд эрт"
    elif hi < 0:
        out["verdict"] = "❌ Алдагдалтай нь батлагдлаа"
    elif promised is not None and hi < promised:
        out["verdict"] = "⚠️ Ашигтай байж болох ч backtest-ийн амласнаас муу"
    elif lo > 0:
        out["verdict"] = "✅ Ашигтай нь батлагдлаа"
    else:
        out["verdict"] = "➖ Тодорхойгүй — ашигтай эсэх нь батлагдаагүй, үргэлжлүүлнэ"
    return out


def forward_for(st, user: str) -> dict:
    """The active market's honest test for one person (FX = the 15m bot's real fills)."""
    since = forward_ms()
    if mkt().name == "fx":
        live = st.get("fx15_live") or {}
        tr = [t for t in live.get("trades") or [] if (t.get("entry_ts") or 0) >= since]
        beliefs = [t["belief"] for t in tr if t.get("belief") is not None]
        return forward([t.get("r") for t in tr], float(np.mean(beliefs)) if beliefs else None)
    rows = st.db.execute("SELECT r_multiple FROM trades WHERE mode=? AND user=? AND status='closed' AND opened_ts>=?",
                         (mkt().mode, user, since)).fetchall()
    return forward([r[0] for r in rows], expected_avg_r())
