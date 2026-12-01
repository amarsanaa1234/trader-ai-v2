"""The 15m learner on OANDA (core/fx15_live.py): sizing caps, one position per pair, and the
learner's exits, against a fake broker."""
import pandas as pd

from core import fx15_live
from core import notifier
from core.storage import Storage


class FakeBroker:
    def __init__(self, nav=100_000.0):
        self.nav, self.pos, self.orders, self.closed = nav, {}, [], []

    def equity(self):
        return self.nav

    def positions(self):
        return dict(self.pos)

    def price(self, s):
        return 150.0 if s.endswith("JPY") else 1.3

    def check_size(self, s, qty, px):
        return qty, "ok"

    def _units(self, s, qty):
        return round(qty)

    def _px(self, s, x):
        return f"{x:.5f}"

    def _order(self, body):
        self.orders.append(body)
        s = body["instrument"]
        units = float(body["units"])
        self.pos[s] = {"side": 1 if units > 0 else -1, "qty": abs(units), "entry": self.price(s)}
        return {"orderFillTransaction": {"price": str(self.price(s))}}

    def close(self, s):
        self.pos.pop(s, None)
        self.closed.append(s)
        return self.price(s)

    def closed_result(self, s, trade):
        return self.price(s), -500.0


def decision(pair, session="london", side=1, dist=0.16, p=0.9):
    t0 = int(pd.Timestamp("2026-11-12 08:15", tz="Europe/London").tz_convert("UTC").timestamp() * 1000)
    return {"pair": pair, "arm": f"{pair}:{session}", "session": session, "side": side, "dist": dist,
            "weight": 1.0, "p_pos": p, "belief": 0.2, "entry_ts": t0}


def test_two_percent_risk_capped_by_leverage_and_one_per_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(fx15_live, "notify", lambda *a, **k: None)
    st, b = Storage(tmp_path / "fx.db"), FakeBroker()
    live = fx15_live.Live(st, b, None)
    d = decision("USD_JPY")
    live.enter([d, decision("USD_JPY", "ny"), decision("GBP_USD", dist=0.0016, p=0.8)], d["entry_ts"])
    assert [o["instrument"] for o in b.orders] == ["USD_JPY", "GBP_USD"]      # the second USD_JPY arm waits
    jpy = live.s["positions"]["USD_JPY"]
    assert jpy["qty"] * 150 <= 12 * b.nav + 1                                 # per-trade notional cap
    assert jpy["risk"] <= 0.02 * b.nav + 1
    total = sum(p["qty"] * p["entry"] for p in b.pos.values())
    assert total <= 25 * b.nav + 1                                            # total notional cap
    assert b.orders[0]["stopLossOnFill"]["distance"] == "0.16000"


def test_time_exit_and_stop_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(fx15_live, "notify", lambda *a, **k: None)
    st, b = Storage(tmp_path / "fx.db"), FakeBroker()
    live = fx15_live.Live(st, b, None)
    d = decision("USD_JPY")
    live.enter([d, decision("GBP_USD", dist=0.0016)], d["entry_ts"])
    b.pos.pop("GBP_USD")                                  # stopped out on OANDA
    before_end = int(pd.Timestamp("2026-11-12 15:30", tz="Europe/London").tz_convert("UTC").timestamp() * 1000)
    live.reconcile(before_end)
    assert [t["pair"] for t in live.s["trades"]] == ["GBP_USD"] and live.s["trades"][0]["reason"] == "stop"
    assert "USD_JPY" in live.s["positions"]
    at_end = int(pd.Timestamp("2026-11-12 16:00", tz="Europe/London").tz_convert("UTC").timestamp() * 1000)
    live.reconcile(at_end)
    assert b.closed == ["USD_JPY"] and live.s["trades"][-1]["reason"] == "session end"


def test_housekeeping_runs_each_job_on_its_own_clock(tmp_path, monkeypatch):
    from core import events, news, orb_learn
    ran = []
    monkeypatch.setattr(events, "refresh", lambda st: ran.append("calendar"))
    monkeypatch.setattr(news, "fetch_headlines", lambda st: ran.append("news"))
    monkeypatch.setattr(news, "score_news", lambda st: None)
    monkeypatch.setattr(orb_learn, "step", lambda st, now: 1 / 0)          # a failing job must not stop the rest
    st, last, t0 = Storage(tmp_path / "fx.db"), {}, 1_800_000_000_000
    fx15_live.housekeeping(st, t0, last)
    fx15_live.housekeeping(st, t0 + 20 * 60_000, last)
    fx15_live.housekeeping(st, t0 + 31 * 60_000, last)
    assert ran == ["calendar", "news", "news"] and set(last) == {"calendar", "news", "brain"}


def test_exit_rules():
    d = {"session": "tokyo", "entry_ts": int(pd.Timestamp("2026-11-12 09:15", tz="Asia/Tokyo").timestamp() * 1000)}
    at = lambda s, tz: int(pd.Timestamp(s, tz=tz).timestamp() * 1000)          # noqa: E731
    assert fx15_live.exit_due(d, at("2026-11-12 14:45", "Asia/Tokyo")) is None
    assert fx15_live.exit_due(d, at("2026-11-12 15:00", "Asia/Tokyo")) == "session end"
    fri = {"session": "ny", "entry_ts": at("2026-11-13 10:00", "America/New_York")}
    assert fx15_live.exit_due(fri, at("2026-11-13 20:00", "UTC")) == "Friday close"


def test_open_bar_padding_lets_a_breakout_on_the_last_closed_candle_start_now():
    """2026-11-19: simulate() enters at the next open and stops two candles before the end,
    so decide() never saw the trade starting now. with_open_bar() pads two flat candles."""
    import pandas as pd
    from core import fx15_live, orb15
    df = pd.DataFrame({"ts": [0, 900_000, 1_800_000], "open": 1.0, "high": 1.0, "low": 1.0, "close": [1.0, 1.0, 1.2]})
    out = fx15_live.with_open_bar(df, 2_700_000)
    assert list(out.ts) == [0, 900_000, 1_800_000, 2_700_000, 3_600_000]
    assert (out.iloc[3:][["open", "high", "low", "close"]] == 1.2).all().all()
    # a signal on the last closed candle (index 2) now opens at the padded candle
    sig = {"dir": [0, 0, 1, 0, 0], "sl": [0.01] * 5, "x": [False] * 5}
    import numpy as np
    feats = out.assign(utc_h=10, dow=1)
    trades, op = orb15.simulate(feats, {k: np.array(v) for k, v in sig.items()}, 0.0)
    assert not trades and op and op["opened"] == 2_700_000


def test_risk_normal_is_never_a_lesson():
    from core import orb_learn
    bad = [{"r": -1.0, "dow": 1, "width": 1.0, "trend": 1.0, "vol": 1.0, "risk": "normal"} for _ in range(80)]
    good = [{"r": 1.0, "dow": 2, "width": 1.0, "trend": 1.0, "vol": 1.0} for _ in range(80)]
    for t in bad + good:
        t.update({k: v for k, v in zip(orb_learn.BUCKETS, [1.0] * len(orb_learn.BUCKETS))})
    rules = orb_learn.lessons(bad + good)
    assert "risk=normal" not in rules


def test_late_oanda_result_is_retried_then_backfilled(monkeypatch):
    """2026-12-01: GBP_USD closed at session end, OANDA listed the trade a moment later, the bot
    recorded 0.00 (real +3,173.80). Now: retry, mark pending, fill it in on a later loop."""
    from core import fx15_live
    monkeypatch.setattr(fx15_live, "notify", lambda *a, **k: None)
    monkeypatch.setattr(fx15_live.time, "sleep", lambda s: None)
    answers = [(None, None)] * 4 + [(1.30308, 3173.80)]
    b = type("B", (), {"closed_result": lambda self, p, t: answers.pop(0)})()
    live = fx15_live.Live.__new__(fx15_live.Live)
    live.b, live.user = b, None
    live.s = {"positions": {"GBP_USD": {}}, "trades": []}
    pos = {"arm": "GBP_USD:london", "session": "london", "side": "short", "entry_ts": 1, "risk": 1419.42}
    live.record_close("GBP_USD", pos, "session end", exit_px=1.303)
    t = live.s["trades"][-1]
    assert t["pending"] and t["pnl"] == 0.0
    live.backfill()
    assert t["pnl"] == 3173.80 and t["r"] == 2.24 and t["exit"] == 1.30308 and "pending" not in t
