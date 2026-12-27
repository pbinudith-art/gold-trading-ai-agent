import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


REGIME_LABELS = {
    0: "RANGE",
    1: "TREND",
    2: "SPIKE",
}


class MarketRegimeAI:
    def __init__(self, n_estimators: int = 80, random_state: int = 42):
        self.model = None
        self.is_trained = False
        self.last_accuracy = 0.0
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        open_p = df["open"].astype(float)

        candle_range = (high - low).replace(0, np.nan)
        body = (close - open_p).abs()

        # True Range / ATR
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(14).mean()
        atr_pct = (atr / close.replace(0, np.nan)) * 100.0

        # Volatility ratio (current range vs average range)
        avg_range = candle_range.rolling(14).mean()
        vol_ratio = (candle_range / avg_range.replace(0, np.nan)).fillna(1.0)

        # Body efficiency ratio (strong body vs choppy wick)
        body_ratio = (body / candle_range).fillna(0.5)

        # EMA slope / trend strength
        ema9 = close.ewm(span=9, adjust=False).mean()
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema_spread = ((ema9 - ema21).abs() / atr.replace(0, np.nan)).fillna(0.0)
        ema_slope = (ema9.diff(3).abs() / atr.replace(0, np.nan)).fillna(0.0)

        # RSI
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        out["atr_pct"] = atr_pct.fillna(0.0)
        out["vol_ratio"] = vol_ratio.clip(0, 10)
        out["body_ratio"] = body_ratio.clip(0, 1)
        out["ema_spread"] = ema_spread.clip(0, 10)
        out["ema_slope"] = ema_slope.clip(0, 10)
        out["rsi_dist"] = (rsi - 50.0).abs()
        return out

    def _create_labels(self, features: pd.DataFrame) -> pd.Series:
        # 2 = SPIKE (abnormal volatility), 1 = TREND (clear EMA separation + slope), 0 = RANGE
        labels = pd.Series(0, index=features.index, dtype=int)
        trend_mask = (features["ema_spread"] >= 0.35) & (features["ema_slope"] >= 0.25)
        spike_mask = features["vol_ratio"] >= 2.2
        labels[trend_mask] = 1
        labels[spike_mask] = 2
        return labels

    def fit(self, df: pd.DataFrame, min_rows: int = 80) -> dict:
        if df is None or len(df) < min_rows:
            self.is_trained = False
            return {"trained": False, "reason": "Not enough candles to train"}

        if not SKLEARN_AVAILABLE:
            self.is_trained = False
            return {"trained": False, "reason": "scikit-learn not installed (using rule fallback)"}

        features = self._build_features(df).iloc[25:].copy()
        labels = self._create_labels(features)

        if labels.nunique() < 2 or len(features) < 50:
            self.is_trained = False
            return {"trained": False, "reason": "Not enough regime diversity in data"}

        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, shuffle=False
        )

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=6,
            random_state=self.random_state,
        )
        self.model.fit(X_train, y_train)
        self.last_accuracy = float(self.model.score(X_test, y_test))
        self.is_trained = True

        return {
            "trained": True,
            "accuracy": round(self.last_accuracy, 3),
            "samples": len(features),
        }

    def predict_regime(self, df: pd.DataFrame, spread_ok: bool = True) -> dict:
        if df is None or len(df) < 25:
            return {
                "regime": "RANGE",
                "confidence": 0.5,
                "allow_trade": False,
                "source": "insufficient_data",
                "reason": "Not enough candles for regime AI",
            }

        features = self._build_features(df)
        latest = features.iloc[[-1]]

        if not spread_ok:
            return {
                "regime": "SPIKE",
                "confidence": 0.99,
                "allow_trade": False,
                "source": "spread_guard",
                "reason": "Wide spread detected",
            }

        if self.is_trained and self.model is not None:
            probs = self.model.predict_proba(latest)[0]
            classes = list(self.model.classes_)
            best_idx = int(np.argmax(probs))
            pred_class = int(classes[best_idx])
            confidence = float(probs[best_idx])
            regime = REGIME_LABELS.get(pred_class, "RANGE")
            source = "random_forest"
        else:
            row = latest.iloc[0]
            if row["vol_ratio"] >= 2.2:
                regime, confidence = "SPIKE", 0.80
            elif row["ema_spread"] >= 0.35 and row["ema_slope"] >= 0.25:
                regime, confidence = "TREND", 0.72
            else:
                regime, confidence = "RANGE", 0.65
            source = "rule_fallback"

        allow_trade = (regime == "TREND" and confidence >= 0.55)
        reason = f"Regime={regime} ({confidence:.0%}, {source})"
        return {
            "regime": regime,
            "confidence": round(confidence, 3),
            "allow_trade": allow_trade,
            "source": source,
            "reason": reason,
        }