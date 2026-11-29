"""DataProvider contract, Axis 2 of the platform. Every source implements this."""

from abc import ABC, abstractmethod

import pandas as pd


class DataProvider(ABC):
    @abstractmethod
    def fetch_bars(self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return bars in canonical schema (see nakagai.data.schema), left-edge UTC labels."""

    def feed(self, timeframe: str) -> str | None:
        """The feed this provider serves `timeframe` from, or None when it
        names none. The sync writers compare it with a cached file's feed
        before fetching, so a change is fetched whole in one request."""
        return None

    def fetch_bars_unmapped(self, symbol: str, timeframe: str, start: pd.Timestamp,
                            end: pd.Timestamp) -> pd.DataFrame | None:
        """fetch_bars with the provider's symbol mapping skipped, or None when
        the provider has no such read (the default).

        A provider that maps tickers through renames and listings can cut a
        live ticker's history at a mapping event. The sync writers ask this
        only when a feed change's whole fetch starts after the cached file's
        first bar, and use the frame only if it reaches back to that bar."""
        return None
