"""fetch_incremental: syncs resume from the last cached bar instead of
re-pulling the whole configured range on every run (Alpaca free tier is
200 req/min per account, shared by every machine using the key)."""

import httpx
import pandas as pd
import pytest

from nakagai.data.base import DataProvider
from nakagai.data.alpaca import (
    AlpacaBarBatchResult,
    AlpacaBarMember,
    AlpacaProvider,
)
from nakagai.data.cache import BarCache
from nakagai.data.schema import empty_bars
from nakagai.data.sync import fetch_incremental, fetch_incremental_multi


class CapturingProvider(DataProvider):
    name = "capturing"

    def __init__(self, make_bars):
        self._make = make_bars
        self.calls: list[tuple] = []

    def fetch_bars(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe, start, end))
        return self._make(4, start=start.strftime("%Y-%m-%d %H:%M"))


START = pd.Timestamp("2026-06-01 13:30", tz="UTC")
END = pd.Timestamp("2026-06-02", tz="UTC")


def test_empty_cache_fetches_the_full_range(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    p = CapturingProvider(make_bars)
    fetch_incremental(cache, p, "SPY", "15m", START, END)
    assert p.calls == [("SPY", "15m", START, END)]


def test_resumes_from_the_last_cached_bar(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    seeded = make_bars(10)
    cache.upsert("SPY", "15m", seeded)
    p = CapturingProvider(make_bars)
    fetch_incremental(cache, p, "SPY", "15m", START, END)
    # the last bar is re-fetched: it may have been cached while still forming
    assert p.calls[0][2] == seeded.index[-1]
    assert p.calls[0][3] == END


def test_stale_cache_resumes_from_last_bar_not_requested_start(tmp_path, make_bars):
    """A start after the cache's last bar must not win, or the cache gets a
    hole that later incremental syncs would never fill."""
    cache = BarCache(tmp_path)
    seeded = make_bars(4, start="2026-05-01 13:30")
    cache.upsert("SPY", "15m", seeded)
    p = CapturingProvider(make_bars)
    fetch_incremental(cache, p, "SPY", "15m", pd.Timestamp("2026-05-20", tz="UTC"), END)
    assert p.calls[0][2] == seeded.index[-1]


def test_start_before_cached_history_forces_a_full_fetch(tmp_path, make_bars):
    """Widening the configured start must backfill the older range."""
    cache = BarCache(tmp_path)
    cache.upsert("SPY", "15m", make_bars(4))
    p = CapturingProvider(make_bars)
    earlier = pd.Timestamp("2026-05-01", tz="UTC")
    fetch_incremental(cache, p, "SPY", "15m", earlier, END)
    assert p.calls[0][2] == earlier


def test_full_ignores_the_cache(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    cache.upsert("SPY", "15m", make_bars(10))
    p = CapturingProvider(make_bars)
    fetch_incremental(cache, p, "SPY", "15m", START, END, full=True)
    assert p.calls == [("SPY", "15m", START, END)]


# -- a split after the backfill -------------------------------------------------
# The vendor re-adjusts its whole history at a split. The writers below see it
# on the re-fetched overlap bar, and end the same call with one full-range file
# on the new basis, the pair no longer listed in cache.rebased.


class SplittingProvider(DataProvider):
    """Serves slices of one fixed history, scaled by the current adjustment
    factor, the way a vendor serves split-adjusted bars."""
    name = "splitting"

    def __init__(self, history, *, max_symbols_per_request=100):
        self.history = history
        self.factor = 1.0
        self.calls: list[tuple] = []
        self.fail_after: int | None = None
        self.max_symbols_per_request = max_symbols_per_request

    def _slice(self, start, end):
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise httpx.ReadTimeout("vendor timed out")
        h = self.history
        return h[(h.index >= start) & (h.index <= end)] * self.factor

    def fetch_bars(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe, start, end))
        return self._slice(start, end)

    def fetch_bars_multi(self, symbols, timeframe, start, end):
        self.calls.append((tuple(symbols), timeframe, start, end))
        frame = self._slice(start, end)
        return AlpacaBarBatchResult(
            tuple(symbols),
            tuple(AlpacaBarMember(s, True, _provider_rows(frame)) for s in symbols),
            "iex",
        )


def test_fetch_incremental_refills_the_whole_range_after_a_split(tmp_path, make_bars):
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    first_end = history.index[9]
    fetch_incremental(cache, p, "SPY", "15m", START, first_end)
    assert len(cache.load("SPY", "15m")) == 10

    p.factor = 0.5
    fetch_incremental(cache, p, "SPY", "15m", START, END)

    pd.testing.assert_frame_equal(cache.load("SPY", "15m"), history * 0.5)
    assert cache.rebased == set()
    assert p.calls[1][2] == first_end, "the tail fetch resumed from the last bar"
    assert p.calls[2] == ("SPY", "15m", START, END), "then the whole range"


def test_fetch_incremental_refills_from_cached_history_before_start(tmp_path, make_bars):
    """History cached before the requested start is part of the range a
    refill restores, or the split would cost it."""
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    fetch_incremental(cache, p, "SPY", "15m", START, history.index[9])

    p.factor = 0.5
    later = history.index[5]
    fetch_incremental(cache, p, "SPY", "15m", later, END)

    assert p.calls[-1][2] == START
    pd.testing.assert_frame_equal(cache.load("SPY", "15m"), history * 0.5)


def test_a_failed_refill_leaves_the_pair_rebased_and_raises(tmp_path, make_bars):
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    fetch_incremental(cache, p, "SPY", "15m", START, history.index[9])

    p.factor = 0.5
    p.fail_after = 2                    # the tail fetch succeeds, the refill fails
    with pytest.raises(httpx.ReadTimeout):
        fetch_incremental(cache, p, "SPY", "15m", START, END)

    assert cache.rebased == {("SPY", "15m")}
    pd.testing.assert_frame_equal(cache.load("SPY", "15m"),
                                  history.iloc[9:] * 0.5)


def test_full_fetch_needs_no_second_request_after_a_split(tmp_path, make_bars):
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    fetch_incremental(cache, p, "SPY", "15m", START, history.index[9])

    p.factor = 0.5
    fetch_incremental(cache, p, "SPY", "15m", START, END, full=True)

    assert len(p.calls) == 2
    pd.testing.assert_frame_equal(cache.load("SPY", "15m"), history * 0.5)
    assert cache.rebased == set()


def test_multi_refills_the_whole_range_after_a_split(tmp_path, make_bars):
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    first_end = history.index[9]
    fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "15m", START, first_end)

    p.factor = 0.5
    fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "15m", START, END)

    for symbol in ("AAPL", "MSFT"):
        pd.testing.assert_frame_equal(cache.load(symbol, "15m"), history * 0.5)
    assert cache.rebased == set()
    assert p.calls[1][2] == first_end
    assert p.calls[2] == (("AAPL", "MSFT"), "15m", START, END), \
        "one batched whole-range refill for the rebased symbols"


def test_multi_failed_refill_leaves_the_symbols_rebased_and_raises(tmp_path, make_bars):
    history = make_bars(20)
    p = SplittingProvider(history)
    cache = BarCache(tmp_path)
    fetch_incremental_multi(cache, p, ["AAPL"], "15m", START, history.index[9])

    p.factor = 0.5
    p.fail_after = 2
    with pytest.raises(httpx.ReadTimeout):
        fetch_incremental_multi(cache, p, ["AAPL"], "15m", START, END)
    assert cache.rebased == {("AAPL", "15m")}


# -- fetch_incremental_multi --------------------------------------------------
# One provider round trip for many symbols. One request carries ONE start, and
# symbols resume at different points, so the batch starts at the earliest resume
# point across the group and lets upsert dedupe the overlap. Refetching a few
# bars for the symbols already caught up is far cheaper than one request each,
# which is the cost this exists to remove.


def _provider_rows(frame):
    return tuple({
        "t": ts.isoformat(),
        "o": row.open,
        "h": row.high,
        "l": row.low,
        "c": row.close,
        "v": row.volume,
    } for ts, row in frame.iterrows())


class CapturingMultiProvider:
    """fetch_bars_multi-shaped. Not a DataProvider subclass: the batch method is
    an AlpacaProvider capability, not part of the one-method ABC contract."""

    def __init__(self, frames: dict, *, max_symbols_per_request: int = 100):
        self._frames = frames
        self.calls: list[tuple] = []
        self.max_symbols_per_request = max_symbols_per_request

    def feed(self, timeframe):
        return "iex"

    def fetch_bars_multi(self, symbols, timeframe, start, end):
        self.calls.append((tuple(symbols), timeframe, start, end))
        return AlpacaBarBatchResult(
            tuple(symbols),
            tuple(AlpacaBarMember(
                s, True, _provider_rows(self._frames.get(s, empty_bars())))
                for s in symbols),
            "iex",
        )


def test_multi_widens_to_the_earliest_resume_point(tmp_path, make_bars):
    """AAPL is caught up further than MSFT. A single request cannot carry two
    starts, so it must take the earlier one or MSFT gets an unfillable hole."""
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(4))                       # ...through 14:15
    cache.upsert("MSFT", "15m", make_bars(2))                       # ...through 13:45
    aapl_last = cache.coverage("AAPL", "15m")[1]
    msft_last = cache.coverage("MSFT", "15m")[1]
    assert msft_last < aapl_last                                    # premise of the test

    p = CapturingMultiProvider({"AAPL": make_bars(2, start="2026-06-01 14:30"),
                                "MSFT": make_bars(4, start="2026-06-01 13:45")})
    written = fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "15m", START, END)

    assert len(p.calls) == 1, "one round trip for the whole group"
    assert p.calls[0][2] == msft_last, "started at the EARLIEST resume point"
    assert written == {"AAPL": 2, "MSFT": 4}


def test_multi_partitions_cold_symbols_instead_of_widening_the_warm_batch(tmp_path, make_bars):
    """One uncached symbol must not drag the caught-up ones back to the full range.

    This was measured, not imagined. With min() taken across the whole group, a
    single symbol Alpaca has no bars for (MMC, on the 101-name house universe)
    contributed `start` itself, so EVERY cycle refetched 40 days for all 101
    symbols and the batching bought almost nothing. Two batched calls, one per
    partition, keeps the warm group's window tiny.
    """
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(4))
    cache.upsert("MSFT", "15m", make_bars(4))
    warm_resume = cache.coverage("AAPL", "15m")[1]

    p = CapturingMultiProvider({"AAPL": make_bars(1), "MSFT": make_bars(1),
                                "COLD": make_bars(1)})
    fetch_incremental_multi(cache, p, ["AAPL", "MSFT", "COLD"], "15m", START, END)

    assert len(p.calls) == 2, "one call for the warm group, one for the cold"
    by_start = {call[2]: set(call[0]) for call in p.calls}
    assert by_start[warm_resume] == {"AAPL", "MSFT"}, "warm group resumed at its own last bar"
    assert by_start[START] == {"COLD"}, "only the cold symbol pays the full range"


def test_multi_makes_one_call_when_every_symbol_is_warm(tmp_path, make_bars):
    """No cold partition means no second request, and the shared start is the
    EARLIEST warm resume point so no symbol is left with a hole."""
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(4))       # ...through 14:15
    cache.upsert("MSFT", "15m", make_bars(2))       # ...through 13:45, the laggard
    msft_last = cache.coverage("MSFT", "15m")[1]
    assert msft_last < cache.coverage("AAPL", "15m")[1]     # premise

    p = CapturingMultiProvider({"AAPL": make_bars(1), "MSFT": make_bars(1)})
    fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "15m", START, END)
    assert len(p.calls) == 1
    assert p.calls[0][2] == msft_last


def test_multi_makes_one_call_when_every_symbol_is_cold(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    p = CapturingMultiProvider({"A": make_bars(1), "B": make_bars(1)})
    written = fetch_incremental_multi(cache, p, ["A", "B"], "15m", START, END)
    assert len(p.calls) == 1
    assert p.calls[0][2] == START
    assert written == {"A": 1, "B": 1}


def test_multi_treats_a_start_before_cached_history_as_cold(tmp_path, make_bars):
    """Widening the configured start must still backfill, so a symbol whose
    history begins after the requested start belongs in the cold partition."""
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(4))                    # starts 13:30
    earlier = pd.Timestamp("2026-05-01", tz="UTC")
    p = CapturingMultiProvider({"AAPL": make_bars(1)})
    fetch_incremental_multi(cache, p, ["AAPL"], "15m", earlier, END)
    assert p.calls[0][2] == earlier


def test_multi_upserts_nothing_for_an_empty_frame(tmp_path):
    """A symbol the provider had no bars for must not raise and must not write."""
    cache = BarCache(tmp_path)
    p = CapturingMultiProvider({})          # every symbol comes back empty
    written = fetch_incremental_multi(cache, p, ["NOSUCH"], "15m", START, END)
    assert written == {"NOSUCH": 0}
    assert cache.load("NOSUCH", "15m").empty


def test_commit_batch_marks_each_upserted_frame(make_bars):
    from nakagai.data.sync import _commit_batch

    class RecordingCache:
        def __init__(self):
            self.frames = []

        def upsert(self, symbol, timeframe, frame):
            self.frames.append(frame)
            return len(frame)

    cache = RecordingCache()
    result = AlpacaBarBatchResult(
        ("SPY",),
        (AlpacaBarMember("SPY", True, _provider_rows(make_bars(3))),),
        "sip",
    )
    _commit_batch(cache, "1d", ["SPY"], result, {})
    assert [f.attrs["feed"] for f in cache.frames] == ["sip"]


def test_commit_batch_lands_a_marked_file(tmp_path, make_bars):
    from nakagai.data.sync import _commit_batch

    cache = BarCache(tmp_path)
    result = AlpacaBarBatchResult(
        ("SPY",),
        (AlpacaBarMember("SPY", True, _provider_rows(make_bars(3))),),
        "sip",
    )
    _commit_batch(cache, "1d", ["SPY"], result, {})
    assert cache.load("SPY", "1d").attrs["feed"] == "sip"
    assert cache.feed("SPY", "1d") == "sip"


# -- a feed change --------------------------------------------------------------
# A daily file written from IEX meets a provider serving SIP. The writers decide
# before fetching: the file is fetched whole, from the earlier of `start` and its
# own first bar, in one call, and only that whole frame replaces it. A request
# that raises or comes back empty leaves the old file whole and on its old feed.

DAILY_START = "2026-06-01 04:00"            # New York midnight, the cache's 1d key


class FeedProvider(DataProvider):
    """Serves slices of one fixed history, every frame marked with `served`."""
    name = "feed"

    def __init__(self, history, served, *, max_symbols_per_request=100,
                 empty=(), omit=()):
        self.history = history
        self.served = served
        self.calls: list[tuple] = []
        self.fail_after: int | None = None
        self.max_symbols_per_request = max_symbols_per_request
        self.empty = set(empty)
        self.omit = set(omit)

    def feed(self, timeframe):
        return self.served

    def _slice(self, start, end):
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise httpx.ReadTimeout("vendor timed out")
        h = self.history
        return h[(h.index >= start) & (h.index <= end)].copy()

    def fetch_bars(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe, start, end))
        frame = self._slice(start, end)
        frame.attrs["feed"] = self.served
        return frame

    def fetch_bars_multi(self, symbols, timeframe, start, end):
        self.calls.append((tuple(symbols), timeframe, start, end))
        rows = _provider_rows(self._slice(start, end))
        return AlpacaBarBatchResult(
            tuple(symbols),
            tuple(AlpacaBarMember(s, s not in self.omit,
                                  () if s in self.empty else rows)
                  for s in symbols),
            self.served,
        )


def _iex_daily(cache, make_bars, symbols, n=20):
    history = make_bars(n, timeframe="1d", start=DAILY_START)
    for symbol in symbols:
        cache.upsert(symbol, "1d", history)                     # unmarked: iex
    return history


def _assert_iex_whole(cache, symbol, history):
    pd.testing.assert_frame_equal(cache.load(symbol, "1d"), history, check_freq=False)
    assert cache.feed(symbol, "1d") == "iex"


def _assert_sip_whole(cache, symbol, history):
    pd.testing.assert_frame_equal(cache.load(symbol, "1d"), history, check_freq=False)
    assert cache.feed(symbol, "1d") == "sip"


def test_fetch_incremental_migrates_a_feed_change_in_one_whole_fetch(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])
    start = history.index[5]                                    # later than the file

    p = FeedProvider(history, "sip")
    fetch_incremental(cache, p, "SPY", "1d", start, history.index[-1])

    assert p.calls == [("SPY", "1d", history.index[0], history.index[-1])], \
        "one call, from the file's own first bar"
    _assert_sip_whole(cache, "SPY", history)
    assert cache.rebased == set()


def test_full_still_reaches_back_to_the_files_first_bar(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])

    p = FeedProvider(history, "sip")
    fetch_incremental(cache, p, "SPY", "1d", history.index[5], history.index[-1],
                      full=True)

    assert p.calls[0][2] == history.index[0]
    _assert_sip_whole(cache, "SPY", history)


def test_a_provider_on_the_same_feed_resumes_from_the_last_bar(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])

    p = FeedProvider(history, "iex")
    fetch_incremental(cache, p, "SPY", "1d", history.index[0], history.index[-1])

    assert p.calls == [("SPY", "1d", history.index[-1], history.index[-1])]
    _assert_iex_whole(cache, "SPY", history)


def test_a_raising_whole_fetch_leaves_the_iex_file_whole(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])

    p = FeedProvider(history, "sip")
    p.fail_after = 0
    with pytest.raises(httpx.ReadTimeout):
        fetch_incremental(cache, p, "SPY", "1d", history.index[0], history.index[-1])

    _assert_iex_whole(cache, "SPY", history)
    assert cache.rebased == set()


def test_a_second_run_after_a_failure_completes_the_migration(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])

    p = FeedProvider(history, "sip")
    p.fail_after = 0
    with pytest.raises(httpx.ReadTimeout):
        fetch_incremental(cache, p, "SPY", "1d", history.index[5], history.index[-1])
    p.fail_after = None
    fetch_incremental(cache, p, "SPY", "1d", history.index[5], history.index[-1])

    assert p.calls[-1][2] == history.index[0]
    _assert_sip_whole(cache, "SPY", history)
    assert cache.rebased == set()


def test_history_older_than_start_survives_the_migration(tmp_path, make_bars):
    """A deep file (the scan's backfill) meets a shallow sync (hydration's
    window): every cached session comes back on the new feed."""
    cache = BarCache(tmp_path)
    _iex_daily(cache, make_bars, ["SPY"], n=730)
    history = make_bars(730, timeframe="1d", start=DAILY_START)
    first, last = cache.coverage("SPY", "1d")

    p = FeedProvider(history, "sip")
    fetch_incremental(cache, p, "SPY", "1d", history.index[-400], history.index[-1])

    loaded = cache.load("SPY", "1d")
    assert len(loaded) == 730
    assert (loaded.index[0], loaded.index[-1]) == (first, last)
    assert cache.feed("SPY", "1d") == "sip"
    assert len(p.calls) == 1


def test_multi_migrates_a_feed_change_in_one_whole_batch(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["AAPL", "MSFT"])
    p = FeedProvider(history, "sip")
    fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "1d",
                            history.index[5], history.index[-1])

    assert p.calls == [(("AAPL", "MSFT"), "1d", history.index[0],
                        history.index[-1])], "one batched whole request, no tail"
    for symbol in ("AAPL", "MSFT"):
        _assert_sip_whole(cache, symbol, history)
    assert cache.rebased == set()


def test_multi_splits_changed_files_out_of_the_warm_tail_batch(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["OLD"])
    marked = history.copy()
    marked.attrs["feed"] = "sip"
    cache.upsert("NEW", "1d", marked)

    p = FeedProvider(history, "sip")
    fetch_incremental_multi(cache, p, ["NEW", "OLD"], "1d",
                            history.index[5], history.index[-1])

    by_start = {call[2]: call[0] for call in p.calls}
    assert by_start == {history.index[-1]: ("NEW",), history.index[0]: ("OLD",)}
    for symbol in ("NEW", "OLD"):
        _assert_sip_whole(cache, symbol, history)


def test_multi_a_failing_request_leaves_its_files_whole_and_migrates_the_others(
        tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["AAPL", "MSFT"])
    p = FeedProvider(history, "sip", max_symbols_per_request=1)
    p.fail_after = 1                        # the first chunk lands, the second raises
    with pytest.raises(httpx.ReadTimeout):
        fetch_incremental_multi(cache, p, ["AAPL", "MSFT"], "1d",
                                history.index[0], history.index[-1])

    _assert_sip_whole(cache, "AAPL", history)
    _assert_iex_whole(cache, "MSFT", history)
    assert cache.rebased == set()


def test_multi_an_empty_member_keeps_its_file_and_the_others_migrate(
        tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["AAPL", "GONE", "MSFT"])
    p = FeedProvider(history, "sip", empty={"GONE"})
    fetch_incremental_multi(cache, p, ["AAPL", "GONE", "MSFT"], "1d",
                            history.index[0], history.index[-1])

    _assert_sip_whole(cache, "AAPL", history)
    _assert_sip_whole(cache, "MSFT", history)
    _assert_iex_whole(cache, "GONE", history)
    assert cache.rebased == {("GONE", "1d")}, "still on iex, so still owed"


def test_multi_an_omitted_member_raises_before_any_file_in_its_chunk_changes(
        tmp_path, make_bars):
    """Omission fails the whole request (see the test below), and nothing in
    the request had been cut to a tail first."""
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["AAPL", "NOSUCH"])
    p = FeedProvider(history, "sip", omit={"NOSUCH"})
    with pytest.raises(ValueError, match="provider omitted requested symbol 'NOSUCH'"):
        fetch_incremental_multi(cache, p, ["AAPL", "NOSUCH"], "1d",
                                history.index[0], history.index[-1])

    _assert_iex_whole(cache, "AAPL", history)
    _assert_iex_whole(cache, "NOSUCH", history)
    assert cache.rebased == set()


@pytest.mark.parametrize("multi", [False, True])
def test_a_symbol_the_new_feed_has_nothing_for_keeps_its_file(
        tmp_path, make_bars, caplog, multi):
    """Delisted or renamed: the new feed returns no bars. The stored file and
    its iex marker stay, and the pair stays in cache.rebased: the file is still
    owed a refill, which a caller must be able to tell from a settled one."""
    history = make_bars(20, timeframe="1d", start=DAILY_START)
    cache = BarCache(tmp_path)
    cache.upsert("GONE", "1d", history)

    p = FeedProvider(history.iloc[:0], "sip")
    with caplog.at_level("WARNING", logger="nakagai.data"):
        if multi:
            fetch_incremental_multi(cache, p, ["GONE"], "1d",
                                    history.index[0], history.index[-1])
        else:
            fetch_incremental(cache, p, "GONE", "1d",
                              history.index[0], history.index[-1])

    pd.testing.assert_frame_equal(cache.load("GONE", "1d"), history, check_freq=False)
    assert cache.feed("GONE", "1d") == "iex"
    assert cache.rebased == {("GONE", "1d")}
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert all(word in warnings[0] for word in ("GONE", "1d", "iex", "sip",
                                                history.index[0].isoformat()))


def _shallow_sip(history, sessions):
    """The new feed's history for the same symbol, starting `sessions` later."""
    return history.iloc[sessions:]


@pytest.mark.parametrize("multi", [False, True])
def test_a_whole_fetch_the_cache_refuses_leaves_the_pair_owed(
        tmp_path, make_bars, caplog, multi):
    """The new feed's history begins after the file's first bar, so the whole
    fetch upsert receives is still a tail: nothing is written, the file stays
    whole on iex, and the pair stays in cache.rebased with one warning naming
    both feeds and both first bars. Reading it as settled would pass stale
    bars off as fresh."""
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])
    p = FeedProvider(_shallow_sip(history, 5), "sip")

    with caplog.at_level("WARNING", logger="nakagai.data"):
        if multi:
            assert fetch_incremental_multi(
                cache, p, ["SPY"], "1d",
                history.index[0], history.index[-1]) == {"SPY": 0}
        else:
            assert fetch_incremental(cache, p, "SPY", "1d",
                                     history.index[0], history.index[-1]) == 0

    assert len(p.calls) == 1, "a second fetch over the same range buys nothing"
    _assert_iex_whole(cache, "SPY", history)
    assert cache.rebased == {("SPY", "1d")}
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert all(word in warnings[0] for word in (
        "SPY", "1d", "iex", "sip",
        history.index[0].isoformat(), history.index[5].isoformat()))


@pytest.mark.parametrize("multi", [False, True])
def test_a_refused_pair_migrates_once_the_provider_reaches_back(
        tmp_path, make_bars, multi):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])
    shallow = FeedProvider(_shallow_sip(history, 5), "sip")
    deep = FeedProvider(history, "sip")

    for p in (shallow, deep):
        if multi:
            fetch_incremental_multi(cache, p, ["SPY"], "1d",
                                    history.index[5], history.index[-1])
        else:
            fetch_incremental(cache, p, "SPY", "1d",
                              history.index[5], history.index[-1])
        if p is shallow:
            assert cache.rebased == {("SPY", "1d")}

    assert deep.calls[0][2] == history.index[0]
    _assert_sip_whole(cache, "SPY", history)
    assert cache.rebased == set()


# -- the unmapped read ----------------------------------------------------------
# A provider's symbol mapping can cut a live ticker's history at a mapping event,
# so the whole fetch for a feed change starts after the file's first bar. The
# sync then asks once more with mapping skipped, and uses that frame only when it
# reaches back to the file's first bar.

class MappingProvider(DataProvider):
    """Per-symbol histories: `mapped` through the ordinary reads, `unmapped`
    through fetch_bars_unmapped; a symbol in neither gets `history`."""
    name = "mapping"

    def __init__(self, history, served="sip", *, mapped=None, unmapped=None,
                 max_symbols_per_request=100):
        self.history = history
        self.served = served
        self.mapped = mapped or {}
        self.unmapped = unmapped or {}
        self.max_symbols_per_request = max_symbols_per_request
        self.calls: list[tuple] = []
        self.unmapped_calls: list[tuple] = []

    def feed(self, timeframe):
        return self.served

    def _slice(self, table, symbol, start, end):
        h = table.get(symbol, self.history)
        frame = h[(h.index >= start) & (h.index <= end)].copy()
        frame.attrs["feed"] = self.served
        return frame

    def fetch_bars(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe, start, end))
        return self._slice(self.mapped, symbol, start, end)

    def fetch_bars_multi(self, symbols, timeframe, start, end):
        self.calls.append((tuple(symbols), timeframe, start, end))
        return AlpacaBarBatchResult(
            tuple(symbols),
            tuple(AlpacaBarMember(
                s, True, _provider_rows(self._slice(self.mapped, s, start, end)))
                for s in symbols),
            self.served,
        )

    def fetch_bars_unmapped(self, symbol, timeframe, start, end):
        self.unmapped_calls.append((symbol, timeframe, start, end))
        return self._slice(self.unmapped, symbol, start, end)


def _sync(cache, p, symbols, start, end, multi):
    if multi:
        return fetch_incremental_multi(cache, p, symbols, "1d", start, end)
    return {symbols[0]: fetch_incremental(cache, p, symbols[0], "1d", start, end)}


@pytest.mark.parametrize("multi", [False, True])
def test_a_mapped_fetch_that_starts_late_migrates_through_the_unmapped_read(
        tmp_path, make_bars, caplog, multi):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["TEVA"])
    p = MappingProvider(history, mapped={"TEVA": _shallow_sip(history, 5)})

    with caplog.at_level("INFO", logger="nakagai.data"):
        written = _sync(cache, p, ["TEVA"], history.index[5], history.index[-1], multi)

    assert len(p.calls) == 1
    assert p.unmapped_calls == [("TEVA", "1d", history.index[0], history.index[-1])], \
        "exactly one extra request, over the same window"
    _assert_sip_whole(cache, "TEVA", history)
    assert cache.rebased == set()
    assert written == {"TEVA": len(history)}
    infos = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert any("TEVA" in m and "unmapped" in m for m in infos)


@pytest.mark.parametrize("multi", [False, True])
def test_an_unmapped_read_that_also_starts_late_keeps_the_file(
        tmp_path, make_bars, caplog, multi):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["GONE"])
    p = MappingProvider(history, mapped={"GONE": _shallow_sip(history, 5)},
                        unmapped={"GONE": _shallow_sip(history, 3)})

    with caplog.at_level("WARNING", logger="nakagai.data"):
        written = _sync(cache, p, ["GONE"], history.index[0], history.index[-1], multi)

    assert written == {"GONE": 0}
    assert len(p.calls) == 1 and len(p.unmapped_calls) == 1
    _assert_iex_whole(cache, "GONE", history)
    assert cache.rebased == {("GONE", "1d")}
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1


@pytest.mark.parametrize("multi", [False, True])
def test_an_empty_unmapped_read_keeps_the_file(tmp_path, make_bars, multi):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["GONE"])
    p = MappingProvider(history, mapped={"GONE": _shallow_sip(history, 5)},
                        unmapped={"GONE": history.iloc[:0]})

    _sync(cache, p, ["GONE"], history.index[0], history.index[-1], multi)

    assert len(p.unmapped_calls) == 1
    _assert_iex_whole(cache, "GONE", history)
    assert cache.rebased == {("GONE", "1d")}


def test_a_duck_typed_multi_provider_without_the_read_keeps_todays_behaviour(
        tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])
    shallow = FeedProvider(_shallow_sip(history, 5), "sip")

    class Bare:
        max_symbols_per_request = 100
        feed = shallow.feed
        fetch_bars_multi = shallow.fetch_bars_multi

    fetch_incremental_multi(cache, Bare(), ["SPY"], "1d",
                            history.index[0], history.index[-1])

    _assert_iex_whole(cache, "SPY", history)
    assert cache.rebased == {("SPY", "1d")}


def test_multi_reads_unmapped_only_for_the_refused_member(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["AAPL", "MSFT", "TEVA"])
    p = MappingProvider(history, mapped={"TEVA": _shallow_sip(history, 5)})

    written = fetch_incremental_multi(cache, p, ["AAPL", "TEVA", "MSFT"], "1d",
                                      history.index[5], history.index[-1])

    assert p.calls == [(("AAPL", "TEVA", "MSFT"), "1d", history.index[0],
                        history.index[-1])], "the batch is never re-requested"
    assert p.unmapped_calls == [("TEVA", "1d", history.index[0], history.index[-1])]
    for symbol in ("AAPL", "MSFT", "TEVA"):
        _assert_sip_whole(cache, symbol, history)
    assert cache.rebased == set()
    assert written == dict.fromkeys(("AAPL", "TEVA", "MSFT"), len(history))


@pytest.mark.parametrize("multi", [False, True])
def test_warm_and_cold_syncs_never_read_unmapped(tmp_path, make_bars, multi):
    cache = BarCache(tmp_path)
    history = make_bars(20, timeframe="1d", start=DAILY_START)
    marked = history.copy()
    marked.attrs["feed"] = "sip"
    cache.upsert("WARM", "1d", marked)
    shallow = _shallow_sip(history, 5)
    p = MappingProvider(history, mapped={"WARM": shallow, "COLD": shallow})

    for symbol in ("WARM", "COLD"):
        _sync(cache, p, [symbol], history.index[0], history.index[-1], multi)

    assert p.unmapped_calls == []
    _assert_sip_whole(cache, "WARM", history)
    _assert_sip_whole(cache, "COLD", shallow)


def test_a_split_refill_never_reads_unmapped(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    history = make_bars(20, timeframe="1d", start=DAILY_START)
    marked = history.copy()
    marked.attrs["feed"] = "sip"
    cache.upsert("SPY", "1d", marked)
    split = history.copy()
    split[["open", "high", "low", "close"]] /= 2
    p = MappingProvider(split)

    fetch_incremental(cache, p, "SPY", "1d", history.index[0], history.index[-1])

    assert len(p.calls) == 2, "the tail, then the split refill"
    assert p.unmapped_calls == []
    _assert_sip_whole(cache, "SPY", split)


def test_a_tail_written_by_another_writer_is_refilled_whole_and_atomically(
        tmp_path, make_bars):
    """A caller with its own batch loop upserts a tail on the new feed. The
    file stays whole on its old feed and the pair is owed; the refill through
    fetch_incremental then migrates it in one whole fetch."""
    cache = BarCache(tmp_path)
    history = _iex_daily(cache, make_bars, ["SPY"])
    tail = history.iloc[-1:].copy()
    tail.attrs["feed"] = "sip"
    cache.upsert("SPY", "1d", tail)
    _assert_iex_whole(cache, "SPY", history)
    assert cache.rebased == {("SPY", "1d")}

    p = FeedProvider(history, "sip")
    fetch_incremental(cache, p, "SPY", "1d", history.index[5], history.index[-1],
                      full=True)
    _assert_sip_whole(cache, "SPY", history)
    assert cache.rebased == set()


def test_multi_raises_when_provider_omits_a_requested_member(tmp_path):
    """Omission is an operational failure, not the successful zero-row answer
    represented by a present member with an explicit empty row sequence."""
    cache = BarCache(tmp_path)

    class OmittingProvider:
        max_symbols_per_request = 100

        def feed(self, timeframe):
            return "iex"

        def fetch_bars_multi(self, symbols, timeframe, start, end):
            return AlpacaBarBatchResult(
                symbols,
                [AlpacaBarMember(symbols[0], False, [])],
                "iex",
            )

    with pytest.raises(ValueError, match="provider omitted requested symbol 'NOSUCH'"):
        fetch_incremental_multi(
            cache, OmittingProvider(), ["NOSUCH"], "15m", START, END)

    assert cache.load("NOSUCH", "15m").empty


def test_multi_full_ignores_cached_coverage(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(10))
    p = CapturingMultiProvider({"AAPL": make_bars(1)})
    fetch_incremental_multi(cache, p, ["AAPL"], "15m", START, END, full=True)
    assert p.calls[0][2] == START


def test_multi_with_no_symbols_makes_no_call(tmp_path):
    cache = BarCache(tmp_path)
    p = CapturingMultiProvider({})
    assert fetch_incremental_multi(cache, p, [], "15m", START, END) == {}
    assert p.calls == []


def test_multi_uppercases_and_dedupes(tmp_path, make_bars):
    cache = BarCache(tmp_path)
    p = CapturingMultiProvider({"AAPL": make_bars(1)})
    written = fetch_incremental_multi(cache, p, ["aapl", "AAPL"], "15m", START, END)
    assert p.calls[0][0] == ("AAPL",)
    assert written == {"AAPL": 1}


def test_multi_dedupes_the_refetched_overlap(tmp_path, make_bars):
    """The widened window refetches bars the cache already had. upsert keeps the
    newer copy of a duplicate ts, so the cache must not grow by the overlap."""
    cache = BarCache(tmp_path)
    cache.upsert("AAPL", "15m", make_bars(4))
    p = CapturingMultiProvider({"AAPL": make_bars(6)})   # 4 overlapping + 2 new
    fetch_incremental_multi(cache, p, ["AAPL"], "15m", START, END)
    assert len(cache.load("AAPL", "15m")) == 6


def test_multi_commits_a_completed_chunk_before_a_later_continuation_fails(
        tmp_path):
    """Buffering all chunks before writes would lose a completed independent
    request when the next logical request fails during pagination."""
    cache = BarCache(tmp_path)
    captured = []
    row = {
        "t": "2026-06-01T13:30:00Z", "o": 1.0, "h": 1.5,
        "l": 0.5, "c": 1.2, "v": 100,
    }

    def handler(request):
        captured.append(request)
        symbols = request.url.params["symbols"]
        token = request.url.params.get("page_token")
        if symbols == "AAPL,MSFT":
            return httpx.Response(200, json={
                "bars": {"AAPL": [row], "MSFT": [row]},
                "next_page_token": None,
            })
        if token == "qqq-continue":
            raise httpx.ReadTimeout("continuation timed out", request=request)
        return httpx.Response(200, json={
            "bars": {"QQQ": [row]},
            "next_page_token": "qqq-continue",
        })

    provider = AlpacaProvider(
        key_id="k", secret="s",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _seconds: None,
        max_symbols_per_request=2,
    )

    with pytest.raises(httpx.ReadTimeout, match="continuation timed out"):
        fetch_incremental_multi(
            cache, provider, ["AAPL", "MSFT", "QQQ"],
            "15m", START, END,
        )

    assert [request.url.params["symbols"] for request in captured] == [
        "AAPL,MSFT",
        "QQQ",
        "QQQ",
    ]
    assert len(cache.load("AAPL", "15m")) == 1
    assert len(cache.load("MSFT", "15m")) == 1
    assert cache.load("QQQ", "15m").empty
