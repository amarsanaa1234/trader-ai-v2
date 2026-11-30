"""Owner 2026-11-30: honest forward test, data health warnings, weekly crypto search."""
from types import SimpleNamespace

from core import data_health, live_check


def test_forward_verdicts():
    assert live_check.forward([0.5] * 5, 0.2)["verdict"].startswith("⏳")
    assert live_check.forward([0.5, -1.5] * 25, 0.2)["verdict"].startswith("❌")
    good = live_check.forward([1.2, -0.4] * 20, 0.1)
    assert good["verdict"].startswith("✅") and good["n"] == 40
    worse = live_check.forward([0.3, -0.1] * 30, 1.5)
    assert worse["verdict"].startswith("⚠️")


def test_source_that_drops_to_zero_everywhere_is_flagged():
    store = {}
    st = SimpleNamespace(get=store.get, set=store.__setitem__)
    sig = lambda crowd, trend: {"parts": {"crowd": crowd, "trend": trend, "breakout": 0.0}}   # noqa: E731
    syms = ["A", "B"]
    assert data_health.dropped_sources(st, {"A": sig(0.5, 1), "B": sig(-0.2, -1)}, syms, {"w_crowd": -0.4}) == []
    assert data_health.dropped_sources(st, {"A": sig(0, 1), "B": sig(0, -1)}, syms, {"w_crowd": -0.4}) == ["crowd"]
    # weight 0 -> ignored; a source that is often 0 anyway (breakout) never fires
    data_health.dropped_sources(st, {"A": sig(0.5, 1), "B": sig(0.3, 1)}, syms, {})
    assert data_health.dropped_sources(st, {"A": sig(0, 1), "B": sig(0, 1)}, syms, {"w_crowd": 0.0}) == []
    # only judged when every symbol has the new candle
    assert data_health.dropped_sources(st, {"A": sig(0, 1)}, syms, {}) == []


def test_crypto_search_space_pruned_and_weekly():
    import markets
    m = markets.get("crypto")
    for k in ("w_tsmom", "w_premium", "w_stocks", "w_usd"):
        assert m.param_space[k][:2] == (0.0, 0.0)
    assert int(m.cfg.get("improve_every_days")) == 7
