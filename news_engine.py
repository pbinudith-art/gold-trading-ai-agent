import datetime
import json
import time
import urllib.request


class FundamentalNewsEngine:
    """
    High-impact USD news events සඳහා:
    1) News release එකට කලින්/පස්සේ safe freeze window එකක් ලබා දීම,
    2) Actual vs Forecast (සහ Previous) data අනුව Gold (XAU) වල fundamental direction bias
       සහ post-news reaction mode එක තීරණය කිරීම.

    External calendar JSON/API feed එකක් තිබේ නම් `feed_url` හරහා fetch කරයි;
    feed එකක් නැති විට හෝ offline අවස්ථාවලදී spread + M1 spike guard සමඟ
    safe fallback mode එකෙන් ක්‍රියා කරයි.
    """

    def __init__(
        self,
        currencies: tuple[str, ...] = ("USD",),
        pre_news_freeze_min: int = 5,
        post_news_freeze_min: int = 2,
        reaction_window_min: int = 25,
        cache_seconds: int = 120,
        feed_url: str | None = None,
    ):
        self.currencies = tuple(c.upper() for c in currencies)
        self.pre_news_freeze_min = max(0, int(pre_news_freeze_min))
        self.post_news_freeze_min = max(0, int(post_news_freeze_min))
        self.reaction_window_min = max(5, int(reaction_window_min))
        self.cache_seconds = max(30, int(cache_seconds))
        self.feed_url = feed_url

        self._last_fetch_ts = 0.0
        self._cached_events: list[dict] = []

    @staticmethod
    def _parse_numeric(val) -> float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip().replace(",", "")
        if not s:
            return None
        mult = 1.0
        if s.endswith("%"):
            s = s[:-1].strip()
        elif s.upper().endswith("K"):
            mult = 1_000.0
            s = s[:-1].strip()
        elif s.upper().endswith("M"):
            mult = 1_000_000.0
            s = s[:-1].strip()
        elif s.upper().endswith("B"):
            mult = 1_000_000_000.0
            s = s[:-1].strip()
        try:
            return float(s) * mult
        except ValueError:
            return None

    @staticmethod
    def _parse_event_time(raw_time) -> datetime.datetime | None:
        if raw_time is None:
            return None
        if isinstance(raw_time, (int, float)):
            try:
                return datetime.datetime.fromtimestamp(float(raw_time))
            except Exception:
                return None
        s = str(raw_time).strip()
        if not s:
            return None
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
        ):
            try:
                dt = datetime.datetime.strptime(s, fmt)
                if dt.tzinfo is not None:
                    dt = dt.astimezone().replace(tzinfo=None)
                return dt
            except ValueError:
                continue
        return None

    @staticmethod
    def _infer_gold_bias_from_surprise(title: str, actual: float | None, forecast: float | None, previous: float | None) -> int:
        """
        Gold (XAU/USD) සඳහා surprise direction:
        - USD data weaker than expected / lower inflation or employment -> Gold bullish (+1)
        - USD data stronger than expected / higher inflation or employment -> Gold bearish (-1)
        """
        ref = forecast if forecast is not None else previous
        if actual is None or ref is None:
            return 0
        if abs(ref) < 1e-9:
            diff = actual - ref
        else:
            diff = (actual - ref) / abs(ref)

        if abs(diff) < 0.01:
            return 0

        title_l = title.lower()
        # Unemployment rate: higher actual = weaker economy = bullish for Gold
        if "unemployment" in title_l or "jobless" in title_l:
            return 1 if actual > ref else -1

        # Standard USD growth / inflation / PMI / PPI / CPI / retail sales:
        # higher actual = stronger USD = bearish for Gold
        return -1 if actual > ref else 1

    def _refresh_events_if_needed(self, now: datetime.datetime) -> list[dict]:
        ts = time.time()
        if (ts - self._last_fetch_ts) < self.cache_seconds and self._cached_events:
            return self._cached_events

        self._last_fetch_ts = ts
        if not self.feed_url:
            return self._cached_events

        try:
            req = urllib.request.Request(
                self.feed_url,
                headers={"User-Agent": "Mozilla/5.0 XM-Bot-NewsEngine/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            data = json.loads(raw)
            events = data if isinstance(data, list) else data.get("events", [])
            parsed: list[dict] = []
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ccy = str(ev.get("currency") or ev.get("country") or "").upper()
                if self.currencies and ccy not in self.currencies:
                    continue
                impact = str(ev.get("impact") or "").lower()
                if impact and impact not in ("high", "red", "3", "medium", "orange", "2"):
                    continue
                ev_time = self._parse_event_time(ev.get("time") or ev.get("date"))
                if ev_time is None:
                    continue
                parsed.append(
                    {
                        "title": str(ev.get("title") or ev.get("event") or "USD News"),
                        "currency": ccy or "USD",
                        "impact": impact or "high",
                        "time": ev_time,
                        "actual": self._parse_numeric(ev.get("actual")),
                        "forecast": self._parse_numeric(ev.get("forecast")),
                        "previous": self._parse_numeric(ev.get("previous")),
                    }
                )
            if parsed:
                self._cached_events = parsed
        except Exception:
            pass

        return self._cached_events

    def evaluate_news_state(
        self,
        live_spread: float = 0.0,
        max_normal_spread: float = 0.65,
        m1_spike_detected: bool = False,
        now: datetime.datetime | None = None,
    ) -> dict:
        now = now or datetime.datetime.now()
        events = self._refresh_events_if_needed(now)

        # 1. Check scheduled high-impact news windows
        for ev in events:
            ev_time: datetime.datetime = ev["time"]
            delta_min = (now - ev_time).total_seconds() / 60.0

            # Pre-news freeze (-pre_news_freeze_min .. 0)
            if -self.pre_news_freeze_min <= delta_min < 0:
                mins_left = abs(delta_min)
                return {
                    "freeze_entries": True,
                    "fundamental_bias": 0,
                    "news_mode": "PRE_NEWS_FREEZE",
                    "summary": f"NewsFreeze: {ev['title']} in {mins_left:.1f}m",
                }

            # Immediate post-news freeze (0 .. +post_news_freeze_min)
            if 0 <= delta_min <= self.post_news_freeze_min:
                return {
                    "freeze_entries": True,
                    "fundamental_bias": 0,
                    "news_mode": "POST_NEWS_FREEZE",
                    "summary": f"NewsFreeze: {ev['title']} just released ({delta_min:.1f}m ago)",
                }

            # Post-news reaction window (+post_news_freeze_min .. +reaction_window_min)
            if self.post_news_freeze_min < delta_min <= self.reaction_window_min:
                bias = self._infer_gold_bias_from_surprise(
                    title=ev["title"],
                    actual=ev["actual"],
                    forecast=ev["forecast"],
                    previous=ev["previous"],
                )
                mode = "REACTION_BUY" if bias == 1 else ("REACTION_SELL" if bias == -1 else "POST_NEWS_ACTIVE")
                return {
                    "freeze_entries": False,
                    "fundamental_bias": bias,
                    "news_mode": mode,
                    "summary": f"{mode} ({ev['title']}, +{delta_min:.1f}m)",
                }

        # 2. Live volatility / spread spike guard fallback
        spread_spike = live_spread > (max_normal_spread * 1.45)
        if spread_spike and m1_spike_detected:
            return {
                "freeze_entries": True,
                "fundamental_bias": 0,
                "news_mode": "SPIKE_GUARD",
                "summary": f"News/SpikeFreeze: Spread={live_spread:.2f} + M1 Spike",
            }

        return {
            "freeze_entries": False,
            "fundamental_bias": 0,
            "news_mode": "NORMAL",
            "summary": "News:NORMAL(0)",
        }