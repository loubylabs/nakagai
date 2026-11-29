"""Incremental bar sync: fetch only what the cache doesn't already hold.

Free-tier providers are the constraint (Alpaca allows 200 requests/min per
account, shared across every machine using the key). A full three-year 15m
backfill is dozens of paginated requests per symbol; resuming from the last
cached bar makes a routine sync cost about one request per symbol/timeframe.

Bars are split-adjusted at fetch time, so a split after the backfill moves the
vendor's whole history onto a new basis. Every resume re-fetches the last
cached bar, and BarCache.upsert compares that overlap bar's open with the
cached copy: a move outside BASIS_BAND replaces the file with the incoming
frame and lists the pair in `cache.rebased`. The writers here then refill the
whole range in the same call and discard the pair, so they end with one
consistent file on the new basis. A refill that raises leaves the pair in
`cache.rebased` and propagates like any provider error.

A feed change is decided before fetching, never after. Each cached file records
its feed, and the provider names the feed it serves (`DataProvider.feed`). When
they differ, the file is fetched WHOLE in one request, from the earlier of
`start` and its own first bar, and that one frame replaces it. A request that
raises or comes back empty leaves the old file whole on its old feed, and the
next sync tries again; nothing is ever cut to a tail first. So does a frame
that starts after the file's first bar (the new feed's history is shorter),
which upsert refuses. Before giving up on such a frame, the writer asks the
provider once more, over the same window, with its symbol mapping skipped
(`DataProvider.fetch_bars_unmapped`), because a mapping event can cut a live
ticker's history short; that frame replaces the file only if it reaches back
to the file's first bar (see _reach_back). A pair leaves `cache.rebased`
only once its file records the provider's feed: a file the sync could not
migrate stays listed as still owed a refill, never reads as settled.

Not every timeframe is fetched. derive_incremental materializes the derived
ones (nakagai/data/resample.py) from bars the cache already holds, for no
provider requests at all; it belongs here because a sync cycle owes it right
after the source timeframe lands.
"""

import logging

import pandas as pd

from nakagai.data.base import DataProvider
from nakagai.data.alpaca import AlpacaBarBatchResult, frame_from_rows
from nakagai.data.cache import LEGACY_FEED, BarCache, starts_after
from nakagai.data.resample import DERIVED, resample_bars
from nakagai.data.schema import WEEK_ALIGNED

log = logging.getLogger(__name__)


def fetch_incremental(cache: BarCache, provider: DataProvider, symbol: str,
                      timeframe: str, start: pd.Timestamp, end: pd.Timestamp,
                      full: bool = False) -> int:
    """Fetch bars into the cache, resuming from the last cached bar.

    The last cached bar is re-fetched (upsert keeps the newer copy) because it
    may have been written while the bar was still forming. Resuming happens
    from the last cached bar even when it predates the requested start, so a
    stale cache never ends up with an unfillable hole. A requested start
    earlier than the cache's first bar forces a full-range fetch, so widening
    the configured start still backfills the missing history.

    A cached file on another feed than the provider's is fetched whole instead,
    from the earlier of `start` and its first bar, `full` or not (see the
    module docstring).

    When the upsert finds the price basis moved (see the module docstring),
    the whole range, from the earlier of `start` and the old first cached bar,
    is re-fetched in the same call, unless the first fetch already covered it.
    Returns the rows upserted by the last write."""
    span = cache.coverage(symbol, timeframe)
    changed = span is not None and _feed_changed(cache, provider, symbol, timeframe)
    fetch_start = start
    if changed:
        fetch_start = min(start, span[0])
    elif not full and span is not None and start >= span[0]:
        fetch_start = span[1]
    frame = provider.fetch_bars(symbol, timeframe, fetch_start, end)
    if changed:
        unmapped = _reach_back(provider, symbol, timeframe, frame, span[0],
                               fetch_start, end)
        if unmapped is not None:
            frame = unmapped
    written = cache.upsert(symbol, timeframe, frame)
    pair = (symbol, timeframe)
    if pair in cache.rebased:
        refill_start = start if span is None else min(start, span[0])
        if refill_start < fetch_start:
            written = cache.upsert(
                symbol, timeframe,
                provider.fetch_bars(symbol, timeframe, refill_start, end))
    if changed or pair in cache.rebased:
        _settle(cache, provider, symbol, timeframe)
    return written


def _reach_back(provider, symbol: str, timeframe: str, frame: pd.DataFrame | None,
                first: pd.Timestamp, start: pd.Timestamp,
                end: pd.Timestamp) -> pd.DataFrame | None:
    """The unmapped frame to migrate a refused feed change with, or None.

    Asked only for a feed change's whole fetch that came back non-empty but
    starting after the cached file's first bar `first` (starts_after, the
    comparison upsert refuses on). The provider is then asked once, over the
    same window, with its symbol mapping skipped (fetch_bars_unmapped; a
    provider without that read, typed or duck-typed, returns None). The frame
    is used only if it names the provider's feed and reaches back to `first`.

    Covering the file's own first bar is also the guard against a reused
    ticker: the unmapped read can return another listing's history under the
    same string, and is accepted only when it reproduces the whole span the
    cache already attributes to this ticker, never when it merely differs."""
    if frame is None or frame.empty or not starts_after(timeframe, frame.index, first):
        return None
    read = getattr(provider, "fetch_bars_unmapped", None)
    unmapped = read(symbol, timeframe, start, end) if read is not None else None
    if (unmapped is None or unmapped.empty
            or unmapped.attrs.get("feed") != provider.feed(timeframe)
            or starts_after(timeframe, unmapped.index, first)):
        return None
    log.info("%s %s: the mapped history starts %s, after the cached first bar "
             "%s; the unmapped read reaches back and replaces the file",
             symbol, timeframe, frame.index.min().isoformat(), first.isoformat())
    return unmapped


def _feed_changed(cache: BarCache, provider, symbol: str, timeframe: str) -> bool:
    """True when the provider names a feed and the cached file records another."""
    serves = provider.feed(timeframe)
    return serves is not None and serves != cache.feed(symbol, timeframe)


def _settle(cache: BarCache, provider, symbol: str, timeframe: str) -> None:
    """End a sync's work on a pair: it leaves cache.rebased only when its file
    records the provider's feed (or the provider names none, or no file).

    A file still on another feed stays listed. Upsert has already warned when
    it refused the frame; an empty fetch reaches here unlisted, so it is
    listed and warned about here."""
    pair = (symbol, timeframe)
    serves = provider.feed(timeframe)
    holds = cache.feed(symbol, timeframe)
    if serves is None or holds is None or holds == serves:
        cache.rebased.discard(pair)
        return
    if pair not in cache.rebased:
        span = cache.coverage(symbol, timeframe)
        log.warning(
            "%s %s: the %s feed returned no bars; the file stays on %s from "
            "%s and is still owed a refill",
            symbol, timeframe, serves, holds,
            span[0].isoformat() if span is not None else "nothing")
        cache.rebased.add(pair)


def _resume_from(timeframe: str, label: pd.Timestamp) -> pd.Timestamp:
    """Where to restart a derive: the last derived label, or for a week the
    Monday of its week, so a Monday bar that landed late rejoins its week."""
    if timeframe not in WEEK_ALIGNED:
        return label
    day = label.tz_convert("UTC").tz_localize(None).normalize()
    monday = day - pd.Timedelta(days=day.weekday())
    return monday.tz_localize("UTC")


def derive_incremental(cache: BarCache, symbol: str, timeframe: str = "4h",
                       full: bool = False, *,
                       now: pd.Timestamp | None = None) -> int:
    """Materialize a derived timeframe into the cache from its source bars.

    The fetch functions above spend provider requests; this one spends nothing
    but CPU, because a derived timeframe (see nakagai/data/resample.py) is
    aggregated from bars the cache already holds. It writes through the same
    cache.upsert, to the same SYMBOL_TF.parquet the backtester reads, so a
    derived bar is indistinguishable downstream from a fetched one and there is
    exactly one implementation behind both the live path and a replay.

    Only a bounded trailing window is re-derived, and the resume point is the
    last derived bar's own LABEL (a week's label may be its Tuesday when the
    Monday bar had not landed, so a week resumes from that week's Monday and is
    re-derived whole). That label is a bucket boundary by
    construction, which is the property the window turns on: starting anywhere
    else would hand resample_bars a truncated first bucket and write a partial
    bar over a complete one. Re-deriving the boundary bucket itself is
    deliberate, not waste; it is the bucket most likely to have been withheld
    as still forming last cycle, and upsert keeps the newer copy, so the
    operation is idempotent. In steady state this is a handful of source rows
    per symbol per cycle instead of three years of them.

    A cold derived cache re-derives everything, and so does a source whose
    history now begins EARLIER than the derived bars do, for the same reason
    fetch_incremental treats a widened start as a full fetch: otherwise the
    backfilled history would never be aggregated and the derived frame would
    keep a hole no later cycle could fill.

    `now` is the caller's clock, handed to resample_bars as evidence that a
    week is over (see its docstring). A live caller passes the bar close it is
    working on; a caller with no clock passes nothing, and a week then waits
    for its Friday bar or a later week's bar.

    A source re-adjusted onto a new price basis shows up as a re-derived
    boundary bucket whose open moved; upsert then replaces the derived file
    with the trailing window, and the whole source is re-derived in the same
    call. A source refilled from another feed does the same: every derived
    frame carries the source file's feed, so the upsert sees the derived
    file's feed differ and replaces.

    The source is read outside the derived file's lock, so another writer can
    refill it from another feed (and re-derive) before this call writes. Just
    before each upsert the source file's feed is read again; if it no longer
    matches the bars in hand, they are stale and nothing more is written (the
    pair keeps any `cache.rebased` listing for the next derive).

    Returns the number of rows upserted by the last write.
    """
    source_tf = DERIVED.get(timeframe)
    if source_tf is None:
        raise ValueError(f"{timeframe!r} is not a derived timeframe "
                         f"(derived: {sorted(DERIVED)})")
    whole = src = cache.load(symbol, source_tf)
    if not len(src.index):
        return 0
    # From the frame just loaded, not cache.feed(): a second read could see a
    # file another writer replaced in between and mark these rows wrongly.
    feed = whole.attrs.get("feed", LEGACY_FEED)
    if not full:
        span = cache.coverage(symbol, timeframe)
        if span is not None and src.index[0] >= span[0]:
            src = src.loc[src.index >= _resume_from(timeframe, span[1])]
    derived = resample_bars(src, timeframe, now=now)
    if derived.empty:
        return 0
    derived.attrs["feed"] = feed
    if cache.feed(symbol, source_tf) != feed:
        return 0
    written = cache.upsert(symbol, timeframe, derived)
    pair = (symbol, timeframe)
    if pair in cache.rebased:
        if len(src.index) < len(whole.index):
            if cache.feed(symbol, source_tf) != feed:
                return written
            rederived = resample_bars(whole, timeframe, now=now)
            rederived.attrs["feed"] = feed
            written = cache.upsert(symbol, timeframe, rederived)
        cache.rebased.discard(pair)
    return written


def fetch_incremental_multi(cache: BarCache, provider, symbols: list[str],
                            timeframe: str, start: pd.Timestamp, end: pd.Timestamp,
                            full: bool = False) -> dict[str, int]:
    """Batch counterpart to fetch_incremental: batched provider round trips for
    many symbols, then a locked upsert per symbol. Returns symbol -> rows
    upserted.

    One request carries one start while symbols resume at different points, so
    the symbols are PARTITIONED rather than reduced to a single min():

    - warm (a cached span covering `start`) share one call beginning at the
      earliest of their last bars, and upsert dedupes the small overlap;
    - cold (no cache, or history starting after `start`) share one call over the
      full range, the same backfill fetch_incremental would do.

    Partitioning rather than min()-ing everything is not a micro-optimization,
    it is the difference between batching working and not. A single cold symbol
    contributes `start` itself, so one min() across the whole group drags every
    warm symbol back to the full window on EVERY cycle. Measured on the 101-name
    house universe: one symbol with no IEX bars (MMC) turned a near-empty
    incremental into a 40-day refetch for all 101, and the warm cycle cost the
    same as a cold backfill.

    Symbols are not bucketed more finely than warm/cold on purpose. The overlap
    within the warm group is bounded by how stale its laggard is, which is one
    cycle in steady state, and more groups means more requests.

    `provider` must expose fetch_bars_multi and feed (AlpacaProvider does);
    this is deliberately not typed as DataProvider, whose contract is the
    single-symbol fetch_bars.

    Cached files on another feed than the provider's (see the module
    docstring) leave both partitions, `full` or not, and share their own
    whole-range group from the earliest of `start` and their first cached bars:
    ceil(N / max_symbols_per_request) logical requests for N such files. Each
    request is all-or-nothing, so one that raises leaves its files whole on
    their old feed, and files committed by earlier requests stay migrated. A
    member whose bars start after the file's first gets one single-symbol
    unmapped read after its chunk commits (_reach_back); the chunk is never
    re-requested. A member still not migrated (no bars, or no unmapped frame
    reaching back) stays in `cache.rebased`.

    A symbol whose upsert found the price basis moved is refilled after its
    chunk commits: the chunk's rebased symbols share one batched whole-range
    request from the earliest of `start` and their old first cached bars, then
    leave `cache.rebased` once their file is on the provider's feed.
    """
    wanted = list(dict.fromkeys(s.upper() for s in symbols if s))
    if not wanted:
        return {}
    spans = {sym: cache.coverage(sym, timeframe) for sym in wanted}
    changed = [sym for sym in wanted if spans[sym] is not None
               and _feed_changed(cache, provider, sym, timeframe)]
    migrating = set(changed)
    rest = [sym for sym in wanted if sym not in migrating]
    groups: list[tuple[pd.Timestamp, list[str], bool]] = []
    if full:
        if rest:
            groups.append((start, rest, False))
    else:
        warm: dict[str, pd.Timestamp] = {}
        cold: list[str] = []
        for sym in rest:
            span = spans[sym]
            if span is not None and start >= span[0]:
                warm[sym] = span[1]
            else:
                cold.append(sym)
        if warm:
            groups.append((min(warm.values()), list(warm), False))
        if cold:
            groups.append((start, cold, False))
    if changed:
        groups.append((min(min(start, spans[sym][0]) for sym in changed),
                       changed, True))
    written: dict[str, int] = dict.fromkeys(wanted, 0)
    step = max(1, int(provider.max_symbols_per_request))
    for group_start, group, whole in groups:
        for offset in range(0, len(group), step):
            chunk = group[offset:offset + step]
            result = provider.fetch_bars_multi(
                chunk, timeframe, group_start, end)
            frames = _commit_batch(cache, timeframe, chunk, result, written)
            if whole:
                for sym in chunk:
                    first = spans[sym][0]
                    unmapped = _reach_back(provider, sym, timeframe, frames.get(sym),
                                           first, min(start, first), end)
                    if unmapped is not None:
                        written[sym] = cache.upsert(sym, timeframe, unmapped)
            _refill_rebased(cache, provider, timeframe, chunk, spans,
                            start, group_start, end, written)
            for sym in chunk:
                if sym in migrating or (sym, timeframe) in cache.rebased:
                    _settle(cache, provider, sym, timeframe)
    return written


def _refill_rebased(cache: BarCache, provider, timeframe: str,
                    chunk: list[str], spans: dict, start: pd.Timestamp,
                    fetched_from: pd.Timestamp, end: pd.Timestamp,
                    written: dict[str, int]) -> None:
    """Refill the chunk's rebased symbols over their whole range.

    A symbol whose whole range the chunk's own request already covered needs
    no second request. The caller settles each symbol after (_settle); a
    refill that raises leaves its symbols in cache.rebased."""
    rebased = [sym for sym in chunk if (sym, timeframe) in cache.rebased]
    if not rebased:
        return
    starts = {sym: start if spans[sym] is None else min(start, spans[sym][0])
              for sym in rebased}
    short = [sym for sym in rebased if starts[sym] < fetched_from]
    if short:
        result = provider.fetch_bars_multi(
            short, timeframe, min(starts[sym] for sym in short), end)
        _commit_batch(cache, timeframe, short, result, written)


def _commit_batch(cache: BarCache, timeframe: str, requested: list[str],
                  result: AlpacaBarBatchResult,
                  written: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Validate and commit one completed logical provider request. Returns
    each member's non-empty frame as handed to upsert."""
    expected = tuple(requested)
    if result.requested != expected:
        raise ValueError(
            f"provider returned requested={result.requested!r}, expected {expected!r}")
    symbols = tuple(member.symbol for member in result.members)
    if symbols != expected:
        raise ValueError(
            f"provider returned members={symbols!r}, expected {expected!r}")
    omitted = tuple(
        member.symbol for member in result.members if not member.present)
    if omitted:
        if len(omitted) == 1:
            detail = f"symbol {omitted[0]!r}"
        else:
            detail = f"symbols {omitted!r}"
        raise ValueError(f"provider omitted requested {detail}")
    frames: dict[str, pd.DataFrame] = {}
    for member in result.members:
        frame = frame_from_rows(list(member.rows), feed=result.feed)
        if not frame.empty:
            frames[member.symbol] = frame
            written[member.symbol] = cache.upsert(
                member.symbol, timeframe, frame)
    return frames
