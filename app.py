"""
AI Business Analytics Assistant  (Task 5 - Week 5)
==================================================

Upload a CSV / Excel file and get an automatic analytics workspace:

  * Data cleaning          - types, dates, currency strings, duplicates, missing values, outliers
  * Automated charts       - interactive dashboard with global filters
  * Trend analysis         - trend strength, growth, seasonality, anomaly detection
  * Sales prediction       - several models, back-tested, best one picked automatically
  * AI-generated insights  - built-in insight engine (+ optional Google Gemini narrative)
  * Natural language Q&A   - ask questions in plain English (works offline, Gemini optional)
  * PDF report generation  - executive report with KPIs, charts, insights and forecast

Run:   streamlit run app.py
"""

from __future__ import annotations

import calendar
import html
import io
import json
import math
import os
import re
import urllib.error
import urllib.request
import warnings
from datetime import datetime
from xml.sax.saxutils import escape as xml_escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
APP_NAME = "AI Business Analytics Assistant"
PALETTE = ["#6C8CFF", "#22D3A6", "#F5A524", "#FF6B8A", "#A78BFA", "#38BDF8", "#F97316", "#84CC16", "#E879F9", "#94A3B8"]
NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "nil", "missing", "#n/a", "undefined"}
DATE_RE = re.compile(
    r"^\s*(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}[\s\-][A-Za-z]{3,9}[\s\-,]+\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
)
FREQ_LABELS = {"Auto": None, "Daily": "D", "Weekly": "W", "Monthly": "M", "Quarterly": "Q"}
PERIOD_WORD = {"D": "day", "W": "week", "M": "month", "Q": "quarter"}
CYCLE = {"D": 7, "W": 52, "M": 12, "Q": 4}
MONTH_NAMES = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTH_ABBR = {"jan": 1, "feb": 2, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
IQR_FACTOR = 5.0


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def fmt(v, dec: int = 2) -> str:
    """Human friendly number formatting."""
    if v is None:
        return "-"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(v) or math.isinf(v):
        return "-"
    a = abs(v)
    if a >= 1e12:
        return f"{v / 1e12:.{dec}f}T"
    if a >= 1e9:
        return f"{v / 1e9:.{dec}f}B"
    if a >= 1e6:
        return f"{v / 1e6:.{dec}f}M"
    if a >= 1000:
        return f"{v:,.0f}"
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.{dec}f}"


def pct_text(v) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "n/a"
    return f"{v:+.1f}%"


def md_inline(text: str) -> str:
    """Escape HTML and convert **bold** to <b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def md_to_rl(text: str) -> str:
    """Escape for reportlab Paragraph and convert **bold** to <b>."""
    text = text.replace("R²", "R-squared")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", xml_escape(text))


def strip_md(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text)


def plabel(ts: pd.Timestamp, code: str) -> str:
    if code == "M":
        return ts.strftime("%b %Y")
    if code == "Q":
        return f"Q{(ts.month - 1) // 3 + 1} {ts.year}"
    if code == "W":
        return "week of " + ts.strftime("%d %b %Y")
    return ts.strftime("%d %b %Y")


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _detect_dayfirst(strs: pd.Series) -> tuple[bool, bool]:
    """For DD/MM vs MM/DD style dates. Returns (dayfirst, ambiguous)."""
    mm = strs.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}")
    mm = mm.dropna()
    if mm.empty:
        return False, False
    a = pd.to_numeric(mm[0], errors="coerce")
    b = pd.to_numeric(mm[1], errors="coerce")
    if (a > 12).any():
        return True, False
    if (b > 12).any():
        return False, False
    return True, True


def _is_id_like(s: pd.Series, name: str) -> bool:
    n = name.lower().strip()
    if re.search(r"(^|[\s_\-])(id|ids|no|num|number|code|index|sku)$", n) or n in {"id", "index"}:
        return True
    if pd.api.types.is_integer_dtype(s) and len(s) > 20 and s.nunique() / max(len(s), 1) > 0.98:
        return "id" in n
    return False


# --------------------------------------------------------------------------------------
# Sample data
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def make_sample() -> pd.DataFrame:
    """A deliberately messy 2-year sales dataset so the cleaning pipeline has real work to do."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    n = 2600
    t = np.arange(len(dates)) / len(dates)
    doy = dates.dayofyear.values
    seasonal = 1 + 0.35 * np.sin(2 * np.pi * (doy - 80) / 365) + 0.45 * np.exp(-((doy - 330) ** 2) / 900)
    weekday = np.where(dates.dayofweek >= 5, 1.25, 1.0)
    p = (1 + 0.7 * t) * seasonal * weekday
    p = p / p.sum()
    order_dates = rng.choice(dates, size=n, p=p)

    catalog = {
        "Laptop": (950, "Electronics"), "Smartphone": (620, "Electronics"), "Monitor": (310, "Electronics"),
        "Printer": (210, "Electronics"), "Headphones": (120, "Accessories"), "Keyboard": (70, "Accessories"),
        "Office Chair": (240, "Furniture"), "Standing Desk": (380, "Furniture"),
    }
    prods = rng.choice(list(catalog), size=n, p=[0.16, 0.16, 0.12, 0.08, 0.14, 0.12, 0.11, 0.11])
    regions = rng.choice(["North", "South", "East", "West", "Central"], size=n, p=[0.30, 0.18, 0.22, 0.20, 0.10])
    reps = rng.choice(["Ayesha Khan", "Bilal Ahmed", "Hina Malik", "Usman Ali", "Sara Iqbal", "Zain Raza"], size=n)
    qty = rng.integers(1, 9, size=n).astype(float)
    price = np.array([catalog[x][0] for x in prods]) * rng.uniform(0.92, 1.08, size=n)
    disc = rng.choice([0, 0.05, 0.10, 0.15, 0.20], size=n, p=[0.45, 0.2, 0.2, 0.1, 0.05])
    revenue = qty * price * (1 - disc)
    profit = revenue * rng.uniform(0.12, 0.34, size=n)

    df = pd.DataFrame({
        "Order ID": [f"ORD-{10001 + i}" for i in range(n)],
        "Date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
        "Region": regions,
        "Product": prods,
        "Category": [catalog[x][1] for x in prods],
        "Sales Rep": reps,
        "Quantity": qty,
        "Unit Price": [f"${x:,.2f}" for x in price],
        "Discount": disc,
        "Revenue": revenue.round(2),
        "Profit": profit.round(2),
    })
    df = df.sort_values("Date").reset_index(drop=True)

    # --- inject realistic mess --------------------------------------------------------
    df.loc[rng.choice(n, 40, replace=False), "Quantity"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "Region"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "Discount"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "Sales Rep"] = ""
    for i in rng.choice(n, 30, replace=False):
        df.loc[i, "Region"] = str(df.loc[i, "Region"]).upper() + " " if isinstance(df.loc[i, "Region"], str) else df.loc[i, "Region"]
    for i in rng.choice(n, 3, replace=False):
        df.loc[i, "Revenue"] = float(df.loc[i, "Revenue"]) * 25
    df = pd.concat([df, df.sample(30, random_state=1)], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_upload(name: str, data: bytes, sheet: str | None) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet else 0)
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            try:
                return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
            except UnicodeDecodeError:
                raise
            except Exception:
                return pd.read_csv(io.BytesIO(data), encoding=enc)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Could not decode the file: {last_err}")


# --------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------
_CURRENCY_RE = r"(?i)pkr|rs\.?|usd|eur|gbp|inr|[$£€₹,\s]"


@st.cache_data(show_spinner=False)
def clean_data(raw: pd.DataFrame, drop_dupes: bool = True, missing: str = "smart", outliers: str = "cap"):
    """Returns (clean_df, log_lines, stats)."""
    log: list[str] = []
    d = raw.copy()
    stats: dict = {
        "rows_before": int(len(d)), "cols_before": int(d.shape[1]), "dupes": 0, "missing_before": 0,
        "missing_after": 0, "missing_filled": 0, "dropped_missing_rows": 0, "outliers": {}, "outliers_total": 0,
        "converted": [], "casing": [],
    }

    # 1. column names -----------------------------------------------------------------
    seen: dict[str, int] = {}
    names = []
    for c in d.columns:
        nm = re.sub(r"\s+", " ", str(c)).strip() or "Column"
        if nm in seen:
            seen[nm] += 1
            nm = f"{nm}_{seen[nm]}"
        else:
            seen[nm] = 0
        names.append(nm)
    d.columns = names

    # 2. empty rows / columns ---------------------------------------------------------
    n0 = len(d)
    d = d.dropna(how="all")
    if n0 - len(d):
        log.append(f"Removed {n0 - len(d)} completely empty rows.")
    empty_cols = [c for c in d.columns if d[c].isna().all()]
    if empty_cols:
        d = d.drop(columns=empty_cols)
        log.append(f"Removed {len(empty_cols)} empty columns: {', '.join(empty_cols)}.")

    # 3. text tidy-up -----------------------------------------------------------------
    for c in d.columns:
        if _is_text(d[c]):
            s = d[c].astype(object).map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
            s = s.map(lambda v: np.nan if isinstance(v, str) and v.lower() in NA_TOKENS else v)
            d[c] = s

    # 4. type inference (numbers stored as text, dates stored as text) ------------------
    for c in list(d.columns):
        col = d[c]
        if pd.api.types.is_datetime64_any_dtype(col):
            if getattr(col.dt, "tz", None) is not None:
                d[c] = col.dt.tz_localize(None)
            continue
        if not _is_text(col):
            continue
        nonnull = col.dropna()
        if nonnull.empty:
            continue
        strs = nonnull.astype(str)
        stripped = strs.str.replace(_CURRENCY_RE, "", regex=True)
        as_num = pd.to_numeric(stripped, errors="coerce")
        if as_num.notna().mean() >= 0.9 and stripped.str.contains(r"\d").mean() >= 0.9:
            converted = pd.to_numeric(col.astype(str).str.replace(_CURRENCY_RE, "", regex=True), errors="coerce")
            bad = int(converted.isna().sum() - col.isna().sum())
            d[c] = converted
            stats["converted"].append((c, "number"))
            log.append(f"Converted '{c}' from text to numbers" + (f" ({bad} unreadable values set to missing)." if bad > 0 else "."))
            continue
        if strs.str.match(DATE_RE).mean() >= 0.9:
            dayfirst, ambiguous = _detect_dayfirst(strs)
            try:
                parsed = pd.to_datetime(col, errors="coerce", format="mixed", dayfirst=dayfirst)
            except (TypeError, ValueError):
                parsed = pd.to_datetime(col, errors="coerce", dayfirst=dayfirst)
            if parsed.notna().sum() >= 0.9 * len(nonnull):
                bad = int(parsed.isna().sum() - col.isna().sum())
                d[c] = parsed
                stats["converted"].append((c, "date"))
                note = ""
                if dayfirst:
                    note = " Read as day-first (DD/MM/YYYY)" + (" because the format was ambiguous." if ambiguous else ".")
                log.append(f"Converted '{c}' to dates" + (f" ({bad} unreadable values set to missing)." if bad > 0 else ".") + note)

    # 5. inconsistent casing ("north", "NORTH ") --------------------------------------
    for c in d.columns:
        if _is_text(d[c]):
            vals = d[c].dropna()
            if vals.empty or not vals.map(lambda v: isinstance(v, str)).all() or vals.nunique() > 500:
                continue
            key = vals.str.lower()
            if key.nunique() < vals.nunique():
                canon = vals.groupby(key).agg(lambda x: x.value_counts().index[0])
                d[c] = d[c].map(lambda v: canon[v.lower()] if isinstance(v, str) else v)
                stats["casing"].append(c)
    if stats["casing"]:
        log.append(f"Standardised inconsistent text casing in: {', '.join(stats['casing'])}.")

    # 6. duplicates -------------------------------------------------------------------
    if drop_dupes:
        n1 = len(d)
        d = d.drop_duplicates()
        stats["dupes"] = int(n1 - len(d))
        if stats["dupes"]:
            log.append(f"Removed {stats['dupes']} duplicate rows.")

    # 7. missing values ---------------------------------------------------------------
    stats["missing_before"] = int(d.isna().sum().sum())
    if stats["missing_before"]:
        if missing == "drop":
            n2 = len(d)
            d = d.dropna()
            stats["dropped_missing_rows"] = int(n2 - len(d))
            log.append(f"Dropped {stats['dropped_missing_rows']} rows containing missing values.")
        elif missing == "smart":
            filled = 0
            for c in d.columns:
                k = int(d[c].isna().sum())
                if not k:
                    continue
                if pd.api.types.is_datetime64_any_dtype(d[c]):
                    n2 = len(d)
                    d = d.dropna(subset=[c])
                    stats["dropped_missing_rows"] += int(n2 - len(d))
                    log.append(f"Dropped {n2 - len(d)} rows with a missing date in '{c}'.")
                elif pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                    d[c] = d[c].fillna(d[c].median())
                    filled += k
                    log.append(f"Filled {k} missing values in '{c}' with the median.")
                else:
                    d[c] = d[c].fillna("Unknown")
                    filled += k
                    log.append(f"Filled {k} missing values in '{c}' with 'Unknown'.")
            stats["missing_filled"] = filled
    stats["missing_after"] = int(d.isna().sum().sum())

    # 8. outliers (extreme only: 5 x IQR) -----------------------------------------------
    flagged_mask = pd.Series(False, index=d.index)
    for c in d.columns:
        s = d[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or _is_id_like(s, c) or s.nunique() <= 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if not iqr or math.isnan(iqr):
            continue
        lo, hi = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
        mask = (s < lo) | (s > hi)
        k = int(mask.sum())
        if k:
            stats["outliers"][c] = k
            flagged_mask |= mask
            if outliers == "cap":
                d[c] = s.clip(lo, hi)
    stats["outliers_total"] = int(sum(stats["outliers"].values()))
    if stats["outliers_total"]:
        if outliers == "cap":
            log.append(f"Capped {stats['outliers_total']} extreme outlier values (beyond 5 x IQR) in: {', '.join(stats['outliers'])}.")
        elif outliers == "remove":
            n3 = len(d)
            d = d[~flagged_mask]
            log.append(f"Removed {n3 - len(d)} rows containing extreme outliers in: {', '.join(stats['outliers'])}.")
        else:
            log.append(f"Flagged {stats['outliers_total']} extreme outlier values in: {', '.join(stats['outliers'])} (kept as-is).")

    d = d.reset_index(drop=True)
    stats["rows_after"] = int(len(d))
    stats["cols_after"] = int(d.shape[1])
    if not log:
        log.append("The dataset was already clean - no changes were needed.")
    return d, log, stats


def detect_roles(d: pd.DataFrame):
    date_cols = [c for c in d.columns if pd.api.types.is_datetime64_any_dtype(d[c])]
    num_cols = [
        c for c in d.columns
        if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]) and not _is_id_like(d[c], c)
    ]
    cat_cols = []
    for c in d.columns:
        if c in date_cols or c in num_cols:
            continue
        s = d[c]
        if pd.api.types.is_bool_dtype(s) or _is_text(s) or isinstance(s.dtype, pd.CategoricalDtype):
            nu = s.nunique(dropna=True)
            if 1 < nu <= 60 and nu < 0.6 * len(d):
                cat_cols.append(c)
    return date_cols, num_cols, cat_cols


def guess_metric(num_cols: list[str]) -> str:
    prefs = ["revenue", "sales", "amount", "total", "profit", "income", "turnover", "price", "value", "cost", "quantity", "qty", "units"]
    for p in prefs:
        for c in num_cols:
            if p in c.lower():
                return c
    return num_cols[0]


# --------------------------------------------------------------------------------------
# Time series analytics
# --------------------------------------------------------------------------------------
def auto_freq(d: pd.DataFrame, date_col: str) -> str:
    span = (d[date_col].max() - d[date_col].min()).days
    return "D" if span <= 120 else "W" if span <= 540 else "M"


def build_series(d: pd.DataFrame, date_col: str, metric: str, agg: str, code: str) -> pd.Series:
    per = d[date_col].dt.to_period(code)
    s = d.groupby(per)[metric].agg(agg)
    if len(s) == 0:
        return s
    full = pd.period_range(s.index.min(), s.index.max())
    s = s.reindex(full)
    if agg in ("sum", "count"):
        s = s.fillna(0)
    else:
        s = s.interpolate().bfill().ffill()
    s.index = s.index.to_timestamp()
    s.name = metric
    return s.astype(float)


def series_bundle(d: pd.DataFrame, date_col: str, metric: str, agg: str, code: str):
    """Returns (full_series, complete_periods_series, last_period_is_partial)."""
    s = build_series(d, date_col, metric, agg, code)
    partial = False
    if len(s) >= 4 and code != "D":
        last_end = pd.Period(d[date_col].max(), freq=code).end_time.normalize()
        partial = bool(d[date_col].max().normalize() < last_end)
    return s, (s.iloc[:-1] if partial else s), partial


def trend_stats(s: pd.Series):
    n = len(s)
    if n < 3:
        return None
    t = np.arange(n).reshape(-1, 1)
    lr = LinearRegression().fit(t, s.values)
    r2 = float(lr.score(t, s.values))
    slope = float(lr.coef_[0])
    mean = float(s.mean())
    rel = slope * (n - 1) / abs(mean) * 100 if mean else 0.0
    direction = "Upward" if rel > 5 and r2 >= 0.2 else "Downward" if rel < -5 and r2 >= 0.2 else "Stable"
    last, prev = float(s.iloc[-1]), float(s.iloc[-2])
    latest_pct = (last - prev) / abs(prev) * 100 if prev else float("nan")
    resid = s.values - lr.predict(t)
    sd = resid.std()
    z = resid / sd if sd else np.zeros(n)
    peak_i, low_i = int(np.argmax(s.values)), int(np.argmin(s.values))
    return {
        "slope": slope, "r2": r2, "rel": rel, "direction": direction, "mean": mean,
        "cv": float(s.std() / abs(mean) * 100) if mean else float("nan"),
        "latest": last, "previous": prev, "latest_pct": latest_pct,
        "peak_label": s.index[peak_i], "peak_value": float(s.iloc[peak_i]),
        "low_label": s.index[low_i], "low_value": float(s.iloc[low_i]),
        "fit": lr.predict(t), "z": z,
    }


def find_anomalies(s: pd.Series, ts: dict, thresh: float = 2.5) -> pd.DataFrame:
    z = ts["z"]
    mask = np.abs(z) >= thresh
    return pd.DataFrame({"Period": s.index[mask], "Value": s.values[mask], "Z-score": np.round(z[mask], 2)})


def seasonality_tables(d: pd.DataFrame, date_col: str, metric: str, agg: str):
    month_tbl = weekday_tbl = None
    m = build_series(d, date_col, metric, agg, "M")
    if len(m) >= 6 and m.index.month.nunique() >= 4:
        g = m.groupby(m.index.month).mean()
        month_tbl = pd.DataFrame({"Month": [calendar.month_abbr[i] for i in g.index], "Value": g.values, "Index": g.values / g.values.mean() * 100})
    dly = build_series(d, date_col, metric, agg, "D")
    if len(dly) >= 14:
        g = dly.groupby(dly.index.dayofweek).mean()
        weekday_tbl = pd.DataFrame({"Day": [WEEKDAYS[i][:3] for i in g.index], "Value": g.values, "Index": g.values / g.values.mean() * 100})
    return month_tbl, weekday_tbl


# ---------------------------- forecasting ----------------------------
def _cyc(idx: pd.DatetimeIndex, code: str) -> np.ndarray:
    if code == "D":
        return np.asarray(idx.dayofweek)
    if code == "W":
        return (idx.isocalendar()["week"].to_numpy(dtype=int) - 1) % 52
    if code == "M":
        return np.asarray(idx.month) - 1
    return np.asarray(idx.quarter) - 1


def _season_k(n: int, code: str) -> int:
    if code == "D":
        return 2 if n >= 21 else 1 if n >= 14 else 0
    if code == "W":
        return 2 if n >= 104 else 1 if n >= 52 else 0
    if code == "M":
        return 2 if n >= 36 else 1 if n >= 18 else 0
    return 1 if n >= 12 else 0


def _design(idx: pd.DatetimeIndex, t: np.ndarray, code: str, k: int) -> np.ndarray:
    parts = [np.asarray(t, dtype=float).reshape(-1, 1)]
    if k > 0:
        c = _cyc(idx, code)
        p = CYCLE[code]
        for j in range(1, k + 1):
            parts.append(np.sin(2 * np.pi * j * c / p).reshape(-1, 1))
            parts.append(np.cos(2 * np.pi * j * c / p).reshape(-1, 1))
    return np.hstack(parts)


def _holt(y: np.ndarray, h: int, alpha: float, beta: float, phi: float = 0.95):
    level = y[0]
    trend = y[1] - y[0] if len(y) > 1 else 0.0
    sse = 0.0
    for v in y[1:]:
        pred = level + phi * trend
        sse += (v - pred) ** 2
        prev = level
        level = alpha * v + (1 - alpha) * pred
        trend = beta * (level - prev) + (1 - beta) * phi * trend
    fc = np.array([level + trend * sum(phi ** i for i in range(1, k + 1)) for k in range(1, h + 1)])
    return fc, sse


def _holt_best(y: np.ndarray, h: int) -> np.ndarray:
    best = None
    for a in (0.1, 0.3, 0.5, 0.7, 0.9):
        for b in (0.05, 0.2, 0.4):
            fc, sse = _holt(y, h, a, b)
            if best is None or sse < best[1]:
                best = (fc, sse)
    return best[0]


def _fit_predict(name: str, y: np.ndarray, idx: pd.DatetimeIndex, fidx: pd.DatetimeIndex, h: int, code: str, k: int) -> np.ndarray:
    n = len(y)
    t = np.arange(n)
    ft = np.arange(n, n + h)
    if name == "Naive (last value)":
        return np.repeat(y[-1], h)
    if name == "Linear trend":
        return LinearRegression().fit(t.reshape(-1, 1), y).predict(ft.reshape(-1, 1))
    if name == "Damped Holt smoothing":
        return _holt_best(y, h)
    if name == "Trend + seasonality (Ridge)":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(_design(idx, t, code, k), y)
        return model.predict(_design(fidx, ft, code, k))
    if name == "Trend + Gradient Boosting":
        lr = LinearRegression().fit(t.reshape(-1, 1), y)
        resid = y - lr.predict(t.reshape(-1, 1))
        gb = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.9, random_state=42)
        gb.fit(_design(idx, t, code, k)[:, 1:], resid)
        return lr.predict(ft.reshape(-1, 1)) + gb.predict(_design(fidx, ft, code, k)[:, 1:])
    raise ValueError(name)


@st.cache_data(show_spinner=False)
def run_forecast(s: pd.Series, code: str, horizon: int):
    """Back-test several models, choose the best by RMSE, refit and forecast."""
    n = len(s)
    if n < 8:
        return None
    k = _season_k(n, code)
    models = ["Linear trend", "Damped Holt smoothing"]
    if k > 0:
        models += ["Trend + seasonality (Ridge)", "Trend + Gradient Boosting"]
    test = max(2, n // 5)
    y = s.values.astype(float)
    idx = s.index
    tr, te = y[:-test], y[-test:]
    rows = []
    for m in models + ["Naive (last value)"]:
        try:
            pred = _fit_predict(m, tr, idx[:-test], idx[-test:], test, code, k)
        except Exception:
            continue
        err = te - pred
        nz = te != 0
        rows.append({
            "Model": m,
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE %": float(np.mean(np.abs(err[nz] / te[nz])) * 100) if nz.any() else float("nan"),
        })
    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    cand = metrics[metrics["Model"] != "Naive (last value)"]
    if cand.empty:
        return None
    best = str(cand.iloc[0]["Model"])
    rmse = float(cand.iloc[0]["RMSE"])
    per = idx.to_period(code)
    fper = pd.period_range(per[-1] + 1, periods=horizon)
    fidx = fper.to_timestamp()
    fc = _fit_predict(best, y, idx, fidx, horizon, code, k)
    nonneg = bool((y >= 0).all())
    if nonneg:
        fc = np.maximum(fc, 0)
    band = 1.96 * rmse
    out = pd.DataFrame({"Period": fidx, "Forecast": fc, "Lower": fc - band, "Upper": fc + band})
    if nonneg:
        out["Lower"] = out["Lower"].clip(lower=0)
    return {"forecast": out, "metrics": metrics, "best": best, "seasonal_terms": k, "test": test}


# --------------------------------------------------------------------------------------
# Insight engine
# --------------------------------------------------------------------------------------
def group_table(d: pd.DataFrame, dim: str, metric: str, agg: str) -> pd.DataFrame:
    g = d.groupby(dim)[metric].agg(agg).sort_values(ascending=False).reset_index()
    g.columns = [dim, metric]
    total = g[metric].sum()
    g["Share %"] = g[metric] / total * 100 if agg == "sum" and total else np.nan
    return g


def ranked_table(d: pd.DataFrame, dim: str, metric: str, agg: str) -> pd.DataFrame:
    """group_table without the 'Unknown' filler category (so it is never reported as the 'weakest' segment)."""
    g = group_table(d, dim, metric, agg)
    known = g[g[dim].astype(str) != "Unknown"]
    return known if len(known) >= 2 else g


def build_insights(d: pd.DataFrame, m: dict):
    metric, agg, code = m["metric"], m["agg"], m["code"]
    period = PERIOD_WORD.get(code, "period")
    out: list[dict] = []
    agg_word = "Total" if agg == "sum" else "Average"
    total = d[metric].sum() if agg == "sum" else d[metric].mean()
    text = f"{agg_word} **{metric}** is **{fmt(total)}** across **{len(d):,}** records"
    if m.get("date_col"):
        text += f" from **{d[m['date_col']].min():%d %b %Y}** to **{d[m['date_col']].max():%d %b %Y}**"
    out.append({"icon": "📌", "title": "Overview", "text": text + ".", "tone": "info"})

    ts, s_cmp = m.get("ts"), m.get("s_cmp")
    if ts:
        tone = "good" if ts["direction"] == "Upward" else "bad" if ts["direction"] == "Downward" else "info"
        icon = "📈" if ts["direction"] == "Upward" else "📉" if ts["direction"] == "Downward" else "➖"
        txt = (
            f"{ts['direction']} trend: {metric} moved about **{ts['rel']:+.1f}%** across the observed window "
            f"(linear fit R² = {ts['r2']:.2f}), averaging **{fmt(ts['slope'])}** per {period}."
        )
        out.append({"icon": icon, "title": "Trend direction", "text": txt, "tone": tone})
        pct = ts["latest_pct"]
        tone = "info" if math.isnan(pct) else "good" if pct >= 0 else "bad"
        txt = f"The latest complete {period} ({plabel(s_cmp.index[-1], code)}) reached **{fmt(ts['latest'])}**, **{pct_text(pct)}** versus the previous {period}."
        if m.get("partial"):
            txt += f" The current {period} is still in progress, so it is excluded from growth and forecast figures."
        out.append({"icon": "🗓️", "title": "Latest period", "text": txt, "tone": tone})
        out.append({
            "icon": "🏔️", "title": "Best and weakest periods",
            "text": f"Peak {period}: **{plabel(ts['peak_label'], code)}** ({fmt(ts['peak_value'])}). Weakest: **{plabel(ts['low_label'], code)}** ({fmt(ts['low_value'])}).",
            "tone": "info",
        })
        if not math.isnan(ts["cv"]):
            level = "high" if ts["cv"] > 40 else "moderate" if ts["cv"] > 20 else "low"
            out.append({"icon": "🌊", "title": "Volatility", "text": f"Period-to-period volatility is **{level}** (coefficient of variation {ts['cv']:.0f}%).", "tone": "warn" if level == "high" else "info"})
        an = find_anomalies(s_cmp, ts)
        if len(an):
            top = an.reindex(an["Z-score"].abs().sort_values(ascending=False).index).head(2)
            desc = "; ".join(f"{plabel(r.Period, code)} ({fmt(r.Value)}, z={r._3:+.1f})" for r in top.itertuples())
            out.append({"icon": "🚨", "title": "Anomalies", "text": f"**{len(an)}** unusual {period}(s) deviate strongly from the trend: {desc}.", "tone": "warn"})

    for dim in m["dims"][:2]:
        g = ranked_table(d, dim, metric, agg)
        if len(g) < 2:
            continue
        top, bot = g.iloc[0], g.iloc[-1]
        if agg == "sum":
            top3 = g["Share %"].head(3).sum()
            txt = f"**{top[dim]}** leads **{dim}** with {fmt(top[metric])} (**{top['Share %']:.1f}%** of total). Top 3 account for {top3:.1f}%. Lowest: **{bot[dim]}** at {fmt(bot[metric])} ({bot['Share %']:.1f}%)."
            tone = "warn" if top["Share %"] >= 50 else "info"
        else:
            txt = f"**{top[dim]}** has the highest average {metric} ({fmt(top[metric])}); **{bot[dim]}** the lowest ({fmt(bot[metric])})."
            tone = "info"
        out.append({"icon": "🏆", "title": f"Top {dim}", "text": txt, "tone": tone})

    if m.get("date_col"):
        mt, wt = m.get("seasonality", (None, None))
        if mt is not None and len(mt):
            hi, lo = mt.loc[mt["Index"].idxmax()], mt.loc[mt["Index"].idxmin()]
            out.append({"icon": "🍂", "title": "Seasonality", "text": f"**{hi['Month']}** is the strongest month ({hi['Index'] - 100:+.0f}% vs an average month); **{lo['Month']}** is the weakest ({lo['Index'] - 100:+.0f}%).", "tone": "info"})
        if wt is not None and len(wt):
            hi, lo = wt.loc[wt["Index"].idxmax()], wt.loc[wt["Index"].idxmin()]
            if hi["Index"] - lo["Index"] >= 10:
                out.append({"icon": "📆", "title": "Weekly pattern", "text": f"**{hi['Day']}** is the busiest weekday ({hi['Index'] - 100:+.0f}% vs average) and **{lo['Day']}** the quietest ({lo['Index'] - 100:+.0f}%).", "tone": "info"})

    nums = m["nums"][:10]
    if len(nums) >= 2:
        corr = d[nums].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                r = corr.loc[a, b]
                if not math.isnan(r) and abs(r) >= 0.5:
                    pairs.append((abs(r), r, a, b))
        for _, r, a, b in sorted(pairs, reverse=True)[:2]:
            kind = "strongly" if abs(r) >= 0.75 else "moderately"
            sign = "positively" if r > 0 else "negatively"
            out.append({"icon": "🔗", "title": "Correlation", "text": f"**{a}** and **{b}** are {kind} {sign} correlated (r = {r:.2f}).", "tone": "info"})

    fc = m.get("fc")
    if fc is not None and ts:
        f = fc["forecast"]
        nxt = float(f["Forecast"].iloc[0])
        chg = (nxt - ts["latest"]) / abs(ts["latest"]) * 100 if ts["latest"] else float("nan")
        out.append({
            "icon": "🔮", "title": "Forecast",
            "text": f"Best model (**{fc['best']}**) projects **{fmt(nxt)}** for {plabel(f['Period'].iloc[0], code)} ({pct_text(chg)} vs latest) and **{fmt(float(f['Forecast'].sum()))}** in total over the next {len(f)} {period}s.",
            "tone": "good" if chg >= 0 else "warn",
        })

    cs = m.get("cstats")
    if cs:
        out.append({
            "icon": "🧹", "title": "Data quality",
            "text": f"Cleaning removed **{cs['dupes']}** duplicates, filled **{cs['missing_filled']}** missing values and handled **{cs['outliers_total']}** extreme outliers, leaving **{cs['rows_after']:,}** of {cs['rows_before']:,} rows.",
            "tone": "info",
        })
    return out


def build_recommendations(d: pd.DataFrame, m: dict) -> list[str]:
    recs: list[str] = []
    metric, agg, code = m["metric"], m["agg"], m["code"]
    period = PERIOD_WORD.get(code, "period")
    ts, fc = m.get("ts"), m.get("fc")
    if ts and ts["direction"] == "Downward":
        recs.append(f"{metric} is trending down: investigate pricing, product mix and channel performance for the most recent {period}s and set a recovery target.")
    elif ts and ts["direction"] == "Upward":
        recs.append(f"{metric} is growing steadily: make sure inventory, staffing and cash flow can support continued growth.")
    if ts and not math.isnan(ts["latest_pct"]) and ts["latest_pct"] <= -10:
        recs.append(f"The latest {period} dropped {abs(ts['latest_pct']):.0f}% - review what changed (promotions ended, stock-outs, seasonality) before it becomes a pattern.")
    for dim in m["dims"][:1]:
        g = ranked_table(d, dim, metric, agg)
        if len(g) >= 3 and agg == "sum":
            if g.iloc[0]["Share %"] >= 40:
                recs.append(f"'{g.iloc[0][dim]}' contributes {g.iloc[0]['Share %']:.0f}% of {metric}: reduce dependency by growing the smaller {dim} segments.")
            recs.append(f"Review pricing, promotion and coverage for the weakest {dim} ('{g.iloc[-1][dim]}') to close the gap with the leaders.")
    mt = m.get("seasonality", (None, None))[0]
    if mt is not None and len(mt):
        hi = mt.loc[mt["Index"].idxmax()]
        recs.append(f"Plan campaigns and stock ahead of {hi['Month']}, historically the strongest month.")
    if fc is not None and ts:
        f = fc["forecast"]
        if f["Forecast"].iloc[-1] < ts["latest"] * 0.9:
            recs.append("The forecast points to a decline: define corrective actions now while there is time to react.")
        else:
            recs.append("Use the forecast range (lower / upper band) as the planning envelope for budgets and targets.")
    cs = m.get("cstats")
    if cs and (cs["missing_before"] or cs["dupes"]):
        recs.append("Improve data capture at the source (mandatory fields, duplicate checks) - the raw file needed cleaning before analysis.")
    if not recs:
        recs.append("Refresh the data regularly and re-run the analysis to keep insights current.")
    return recs[:6]


# --------------------------------------------------------------------------------------
# Gemini (optional)
# --------------------------------------------------------------------------------------
def call_gemini(prompt: str, api_key: str, model: str = GEMINI_DEFAULT_MODEL, timeout: int = 60) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1200}}).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "x-goog-api-key": api_key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="ignore")[:300]
        raise RuntimeError(f"Gemini API error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Gemini: {exc.reason}") from exc
    try:
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError):
        raise RuntimeError("Gemini returned an empty response.")


def build_context(d: pd.DataFrame, m: dict, insights: list[dict]) -> str:
    metric, agg, code = m["metric"], m["agg"], m["code"]
    lines = [
        f"Dataset: {len(d):,} rows, columns: {', '.join(map(str, d.columns))}.",
        f"Primary metric: {metric} (aggregation: {agg}). Overall value: {fmt(d[metric].sum() if agg == 'sum' else d[metric].mean())}.",
    ]
    if m.get("date_col"):
        lines.append(f"Date range: {d[m['date_col']].min():%Y-%m-%d} to {d[m['date_col']].max():%Y-%m-%d}; analysis granularity: {PERIOD_WORD[code]}.")
    for dim in m["dims"][:3]:
        g = group_table(d, dim, metric, agg).head(8)
        lines.append(f"{metric} by {dim}: " + "; ".join(f"{r[dim]}={fmt(r[metric])}" for _, r in g.iterrows()))
    s = m.get("s")
    if s is not None and len(s):
        tail = s.tail(12)
        lines.append(f"Recent {PERIOD_WORD[code]}ly {metric}: " + "; ".join(f"{plabel(i, code)}={fmt(v)}" for i, v in tail.items()))
    if m.get("fc") is not None:
        f = m["fc"]["forecast"]
        lines.append("Forecast: " + "; ".join(f"{plabel(r.Period, code)}={fmt(r.Forecast)}" for r in f.itertuples()))
    lines.append("Automated insights: " + " | ".join(strip_md(i["text"]) for i in insights))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Natural language query engine (offline)
# --------------------------------------------------------------------------------------
def _word_re(term: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?:s|es)?(?![a-z0-9])")


def _themed(fig: go.Figure, h: int = 380, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=h, margin=dict(l=10, r=10, t=52, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#C9D3F0"), colorway=PALETTE,
        showlegend=legend, hoverlabel=dict(bgcolor="#131A2E"), title=dict(font=dict(size=15)),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def answer_query(q: str, d: pd.DataFrame, ctx: dict) -> dict:
    ql = " " + q.lower().strip() + " "
    date_col, num_cols, cat_cols = ctx["date_col"], ctx["nums"], ctx["dims_all"]
    res: dict = {"text": "", "table": None, "fig": None, "interp": ""}

    def kw(pat: str):
        return re.search(pat, ql)

    def mentioned(col: str) -> bool:
        name = col.lower()
        return any(_word_re(v).search(ql) for v in {name, name.replace("_", " ")})

    # ---- metric / dimensions ---------------------------------------------------------
    nums = [c for c in num_cols if mentioned(c)]
    metric = nums[0] if nums else ctx["metric"]
    cats_m = [c for c in cat_cols if mentioned(c)]

    filters: dict[str, list[str]] = {}
    for c in cat_cols:
        vals = d[c].dropna().astype(str).unique()
        if len(vals) > 200:
            continue
        hit = [v for v in vals if len(v) >= 3 and _word_re(v.lower()).search(ql)]
        if hit:
            filters[c] = hit

    def explicit_group(col: str) -> bool:
        nm = re.escape(col.lower().replace("_", " "))
        return bool(re.search(rf"\b(by|per|each|across|every)\s+(the\s+)?{nm}", ql) or re.search(rf"{nm}s?[\s-]*wise", ql))

    dims = [c for c in cats_m if not (c in filters and not explicit_group(c))]

    # ---- time handling -----------------------------------------------------------------
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", ql)]
    if date_col:
        max_year = int(d[date_col].max().year)
        if kw(r"\b(this|current) year\b"):
            years.append(max_year)
        if kw(r"\b(last|previous) year\b"):
            years.append(max_year - 1)
    months: list[int] = []
    for name, num in MONTH_NAMES.items():
        if name == "may":
            if re.search(r"\b(in|of|during|for|on|since|until)\s+may\b", ql):
                months.append(num)
        elif re.search(rf"\b{name}\b", ql):
            months.append(num)
    for ab, num in MONTH_ABBR.items():
        if re.search(rf"\b{ab}\b", ql) and num not in months:
            months.append(num)

    tg = None
    if date_col:
        if kw(r"\b(weekday|weekdays|day of (the )?week|days of the week)\b"):
            tg = "weekday"
        elif kw(r"\b(yearly|annual|annually|per year|by year|each year|year over year|yoy|year[\s-]*wise)\b"):
            tg = "year"
        elif kw(r"\b(quarterly|per quarter|by quarter|each quarter|quarter)\b"):
            tg = "quarter"
        elif kw(r"\b(monthly|per month|by month|each month|month[\s-]*wise|month over month|month)\b"):
            tg = "month"
        elif kw(r"\b(weekly|per week|by week|each week|week)\b"):
            tg = "week"
        elif kw(r"\b(daily|per day|by day|each day|day)\b"):
            tg = "day"
        elif kw(r"\b(trend|over time|growth|growing|trending|change over time|evolution)\b"):
            tg = {"D": "day", "W": "week", "M": "month", "Q": "quarter"}[ctx["code"]]
        if len(set(years)) >= 2 and tg is None:
            tg = "year"

    hi = kw(r"\b(highest|best|top|most|largest|biggest|maximum|max|peak|leading|greatest)\b")
    lo = kw(r"\b(lowest|worst|least|smallest|minimum|min|bottom|weakest|fewest)\b")
    m_top = re.search(r"\b(?:top|bottom|best|worst)\s+(\d+)\b", ql)
    top_n = int(m_top.group(1)) if m_top else None

    how = None
    if kw(r"\b(average|avg|mean)\b"):
        how = "mean"
    elif kw(r"\bmedian\b"):
        how = "median"
    elif kw(r"\b(total|sum)\b"):
        how = "sum"
    how = how or ctx["agg"]
    how_word = {"sum": "Total", "mean": "Average", "median": "Median"}[how]

    # ---- apply filters -------------------------------------------------------------------
    w = d
    desc_filters = []
    if date_col and years:
        w = w[w[date_col].dt.year.isin(years)]
        desc_filters.append("Year = " + ", ".join(str(y) for y in sorted(set(years))))
    if date_col and months and tg != "month":
        w = w[w[date_col].dt.month.isin(months)]
        desc_filters.append("Month = " + ", ".join(calendar.month_abbr[x] for x in sorted(set(months))))
    for c, v in filters.items():
        w = w[w[c].astype(str).isin(v)]
        desc_filters.append(f"{c} = {', '.join(v)}")
    res["interp"] = (
        f"Metric: {metric} - Aggregation: {how_word} - Grouped by: "
        f"{(', '.join(dims) if dims else (tg if tg else 'none'))} - Filters: {'; '.join(desc_filters) if desc_filters else 'none'}"
    )
    if w.empty:
        res["text"] = "No records match those filters, so there is nothing to calculate. Try a different period or value."
        return res

    # ---- time questions without a date column ---------------------------------------------------
    if not date_col and kw(r"\b(forecast|predict|prediction|projected|projection|future|monthly|weekly|daily|yearly|quarterly|trend|over time|growth)\b"):
        res["text"] = "This dataset has no date column, so time-based questions (trends, forecasts, monthly figures) are not available. Pick a date column in the sidebar (Column mapping) if one exists."
        return res

    # ---- intent: forecast ------------------------------------------------------------------
    if date_col and kw(r"\b(forecast|predict|prediction|predicted|projected|projection|future|expect|expected|next \d* ?(day|week|month|quarter|year)s?)\b"):
        code = ctx["code"]
        m_h = re.search(r"next\s+(\d+)?\s*(day|week|month|quarter|year)s?", ql)
        cnt = int(m_h.group(1)) if m_h and m_h.group(1) else 1 if m_h else 3
        unit_days = {"day": 1, "week": 7, "month": 30, "quarter": 91, "year": 365}[m_h.group(2)] if m_h else {"D": 1, "W": 7, "M": 30, "Q": 91}[code]
        horizon = int(min(36, max(1, round(cnt * unit_days / {"D": 1, "W": 7, "M": 30, "Q": 91}[code]))))
        s_full, s_cmp, _ = series_bundle(w, date_col, metric, how if how != "median" else "sum", code)
        fc = run_forecast(s_cmp, code, horizon)
        if fc is None:
            res["text"] = f"There are not enough {PERIOD_WORD[code]}s of history (need at least 8) to build a reliable forecast."
            return res
        f = fc["forecast"]
        res["text"] = (
            f"Forecast for **{metric}** using **{fc['best']}**: **{fmt(f['Forecast'].iloc[0])}** in {plabel(f['Period'].iloc[0], code)}"
            f" and **{fmt(f['Forecast'].sum())}** in total over the next {horizon} {PERIOD_WORD[code]}(s)."
        )
        tbl = f.copy()
        tbl["Period"] = tbl["Period"].map(lambda x: plabel(x, code))
        res["table"] = tbl.round(2)
        res["fig"] = forecast_figure(s_full, f, metric)
        return res

    # ---- intent: correlation -----------------------------------------------------------------
    if kw(r"correlat|relationship between|related to|relation between"):
        pool = [c for c in nums] or [ctx["metric"]]
        if len(pool) >= 2:
            a, b = pool[0], pool[1]
            r = w[[a, b]].corr().iloc[0, 1]
            strength = "very strong" if abs(r) >= 0.8 else "strong" if abs(r) >= 0.6 else "moderate" if abs(r) >= 0.4 else "weak"
            res["text"] = f"**{a}** and **{b}** have a **{strength} {'positive' if r > 0 else 'negative'}** correlation (r = {r:.2f})."
            res["fig"] = _themed(px.scatter(w, x=a, y=b, opacity=0.6, trendline=None, title=f"{a} vs {b}"))
        else:
            a = pool[0]
            others = [c for c in num_cols if c != a]
            if not others:
                res["text"] = "I need at least two numeric columns to compute a correlation."
                return res
            cor = w[[a] + others].corr()[a].drop(a).sort_values(key=abs, ascending=False)
            res["text"] = f"**{cor.index[0]}** has the strongest relationship with **{a}** (r = {cor.iloc[0]:.2f})."
            res["table"] = cor.rename("Correlation").reset_index().rename(columns={"index": "Column"}).round(3)
            res["fig"] = _themed(px.bar(cor.reset_index(), x="index", y=a, title=f"Correlation with {a}"))
            res["fig"].update_layout(xaxis_title=None, yaxis_title="r")
        return res

    # ---- intent: describe --------------------------------------------------------------------
    if kw(r"\b(summary|summarize|summarise|overview|describe|statistics|stats|profile)\b"):
        desc = w[[metric]].describe().T
        res["table"] = desc.round(2).reset_index().rename(columns={"index": "Column"})
        res["text"] = f"Summary of **{metric}** over {len(w):,} records: mean {fmt(w[metric].mean())}, median {fmt(w[metric].median())}, min {fmt(w[metric].min())}, max {fmt(w[metric].max())}."
        return res

    # ---- intent: counts -----------------------------------------------------------------------
    if kw(r"\b(how many|count|number of|no of|no\. of)\b"):
        if dims:
            vc = w[dims[0]].value_counts().reset_index()
            vc.columns = [dims[0], "Records"]
            res["table"] = vc
            res["text"] = f"**{vc.iloc[0][dims[0]]}** has the most records ({int(vc.iloc[0]['Records']):,}) out of {len(w):,}."
            res["fig"] = _themed(px.bar(vc.head(15), x=dims[0], y="Records", title=f"Records by {dims[0]}"))
        else:
            res["text"] = f"There are **{len(w):,}** records" + (" matching your filters." if desc_filters else " in the current data.")
        return res

    # ---- intent: time grouping ------------------------------------------------------------------
    if tg and date_col:
        dd = w.copy()
        if tg == "weekday":
            key = dd[date_col].dt.day_name()
            g = dd.groupby(key)[metric].agg(how).reindex(WEEKDAYS).dropna()
            tbl = g.reset_index()
            tbl.columns = ["Weekday", metric]
        else:
            code = {"year": "Y", "quarter": "Q", "month": "M", "week": "W", "day": "D"}[tg]
            per = dd[date_col].dt.to_period(code)
            g = dd.groupby(per)[metric].agg(how)
            tbl = g.reset_index()
            tbl.columns = ["Period", metric]
            tbl["Period"] = tbl["Period"].dt.to_timestamp()
            if tg == "year":
                tbl["Period"] = tbl["Period"].dt.year.astype(str)
        label = tbl.columns[0]
        if len(tbl) == 0:
            res["text"] = "No data available for that breakdown."
            return res
        best_i, worst_i = tbl[metric].idxmax(), tbl[metric].idxmin()

        def lab(x):
            if isinstance(x, pd.Timestamp):
                return plabel(x, {"month": "M", "quarter": "Q", "week": "W", "day": "D"}.get(tg, "D"))
            return str(x)

        if (hi or lo) and not (hi and lo):
            i = best_i if hi else worst_i
            res["text"] = f"**{lab(tbl.loc[i, label])}** has the {'highest' if hi else 'lowest'} {metric.lower()} ({how_word.lower()}): **{fmt(tbl.loc[i, metric])}**."
        else:
            first, last = float(tbl[metric].iloc[0]), float(tbl[metric].iloc[-1])
            chg = (last - first) / abs(first) * 100 if first else float("nan")
            res["text"] = (
                f"{how_word} **{metric}** by {tg}: highest at **{lab(tbl.loc[best_i, label])}** ({fmt(tbl.loc[best_i, metric])}), "
                f"lowest at **{lab(tbl.loc[worst_i, label])}** ({fmt(tbl.loc[worst_i, metric])})."
                + (f" From the first to the last {tg} it changed by **{pct_text(chg)}**." if len(tbl) > 1 and tg != "weekday" else "")
            )
        show = tbl.copy()
        if pd.api.types.is_datetime64_any_dtype(show[label]):
            fig = px.line(show, x=label, y=metric, markers=True, title=f"{how_word} {metric} by {tg}")
        else:
            fig = px.bar(show, x=label, y=metric, title=f"{how_word} {metric} by {tg}")
        res["fig"] = _themed(fig)
        show2 = show.copy()
        if pd.api.types.is_datetime64_any_dtype(show2[label]):
            show2[label] = show2[label].map(lab)
        res["table"] = show2.round(2)
        return res

    # ---- intent: dimension breakdown -----------------------------------------------------------------
    if dims:
        dim = dims[0]
        g = w.groupby(dim)[metric].agg(how).sort_values(ascending=False).reset_index()
        g.columns = [dim, metric]
        if how == "sum" and g[metric].sum():
            g["Share %"] = (g[metric] / g[metric].sum() * 100).round(1)
        ascending = bool(lo and not hi)
        g = g.sort_values(metric, ascending=ascending).reset_index(drop=True)
        shown = g.head(top_n if top_n else 15)
        lead = g.iloc[0]
        res["text"] = (
            f"**{lead[dim]}** has the {'lowest' if ascending else 'highest'} {metric.lower()} ({how_word.lower()}) by {dim}: **{fmt(lead[metric])}**"
            + (f" ({lead['Share %']:.1f}% of the total)." if "Share %" in g.columns else ".")
        )
        if len(dims) > 1:
            res["text"] += f" (Grouped by the first column mentioned: {dim}.)"
        fig = px.bar(shown.iloc[::-1], x=metric, y=dim, orientation="h", title=f"{how_word} {metric} by {dim}")
        res["fig"] = _themed(fig, h=max(320, 34 * len(shown) + 120))
        res["table"] = shown.round(2)
        return res

    # ---- scalar answers -----------------------------------------------------------------------------------
    if (hi or lo) and not (hi and lo) and kw(r"\b(order|orders|sale|sales|transaction|transactions|record|records|single|row)\b"):
        i = w[metric].idxmax() if hi else w[metric].idxmin()
        row = w.loc[[i]]
        res["text"] = f"The {'highest' if hi else 'lowest'} single {metric} record is **{fmt(w.loc[i, metric])}**."
        res["table"] = row.reset_index(drop=True)
        return res
    value = getattr(w[metric], {"sum": "sum", "mean": "mean", "median": "median"}[how])()
    res["text"] = f"{how_word} **{metric}**: **{fmt(value)}** across {len(w):,} records" + (" (filters applied)." if desc_filters else ".")
    if not (nums or filters or years or months):
        res["text"] += " Tip: try questions like *'top 5 products by revenue'*, *'monthly sales in 2024'*, or *'forecast next 3 months'*."
    return res


# --------------------------------------------------------------------------------------
# Plotly figures
# --------------------------------------------------------------------------------------
def trend_figure(s: pd.Series, metric: str, ma_window: int, partial: bool, anomalies: pd.DataFrame | None = None, code: str = "M") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s.index, y=s.values, mode="lines+markers", name=metric, line=dict(color=PALETTE[0], width=2.6),
        marker=dict(size=5), fill="tozeroy", fillcolor="rgba(108,140,255,.10)",
        hovertemplate="%{x|%d %b %Y}<br>" + metric + ": %{y:,.2f}<extra></extra>",
    ))
    if ma_window > 1 and len(s) >= ma_window:
        fig.add_trace(go.Scatter(x=s.index, y=s.rolling(ma_window).mean(), mode="lines", name=f"{ma_window}-period average", line=dict(color=PALETTE[1], width=2.2, dash="dash")))
    if len(s) >= 3:
        lr = LinearRegression().fit(np.arange(len(s)).reshape(-1, 1), s.values)
        fig.add_trace(go.Scatter(x=s.index, y=lr.predict(np.arange(len(s)).reshape(-1, 1)), mode="lines", name="Linear trend", line=dict(color=PALETTE[2], width=1.8, dash="dot")))
    if partial:
        fig.add_trace(go.Scatter(x=[s.index[-1]], y=[s.values[-1]], mode="markers", name="Period in progress", marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=PALETTE[2], width=2.5))))
    if anomalies is not None and len(anomalies):
        fig.add_trace(go.Scatter(x=anomalies["Period"], y=anomalies["Value"], mode="markers", name="Anomaly", marker=dict(size=11, color=PALETTE[3], symbol="diamond", line=dict(color="white", width=1))))
    _themed(fig, h=400, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    return fig


def forecast_figure(s: pd.Series, f: pd.DataFrame, metric: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name="History", line=dict(color=PALETTE[0], width=2.6), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=list(f["Period"]) + list(f["Period"])[::-1], y=list(f["Upper"]) + list(f["Lower"])[::-1], fill="toself", fillcolor="rgba(34,211,166,.15)", line=dict(width=0), name="95% range", hoverinfo="skip"))
    xs = [s.index[-1]] + list(f["Period"])
    ys = [s.values[-1]] + list(f["Forecast"])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="Forecast", line=dict(color=PALETTE[1], width=2.8, dash="dash"), marker=dict(size=6)))
    _themed(fig, h=420, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified", title=None)
    fig.update_yaxes(title=metric)
    return fig


# --------------------------------------------------------------------------------------
# PDF report
# --------------------------------------------------------------------------------------
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _mpl_style(ax, axis: str = "y"):
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda v, _: fmt(v, 1))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#B8C0D9")
    ax.spines["bottom"].set_color("#B8C0D9")
    ax.tick_params(colors="#4B5675", labelsize=8)
    ax.grid(axis="y", color="#E6E9F2", linewidth=0.8)
    ax.set_axisbelow(True)


def mpl_trend(s: pd.Series, metric: str, ma: int) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(s.index, s.values, color=PALETTE[0], linewidth=2.2, marker="o", markersize=3.5, label=metric)
    ax.fill_between(s.index, s.values, alpha=0.10, color=PALETTE[0])
    if len(s) >= ma > 1:
        ax.plot(s.index, s.rolling(ma).mean(), color=PALETTE[1], linewidth=2, linestyle="--", label=f"{ma}-period average")
    if len(s) >= 3:
        lr = LinearRegression().fit(np.arange(len(s)).reshape(-1, 1), s.values)
        ax.plot(s.index, lr.predict(np.arange(len(s)).reshape(-1, 1)), color=PALETTE[2], linewidth=1.6, linestyle=":", label="Linear trend")
    ax.set_title(f"{metric} over time", loc="left", fontsize=11, fontweight="bold", color="#1B2447")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    _mpl_style(ax)
    fig.autofmt_xdate()
    return _png(fig)


def mpl_bar(g: pd.DataFrame, dim: str, metric: str) -> bytes:
    g = g.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(2.6, 0.38 * len(g) + 0.9)))
    ax.barh(g[dim].astype(str), g[metric], color=PALETTE[0])
    ax.set_title(f"{metric} by {dim} (top {len(g)})", loc="left", fontsize=11, fontweight="bold", color="#1B2447")
    _mpl_style(ax, axis="x")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#E6E9F2", linewidth=0.8)
    for i, v in enumerate(g[metric]):
        ax.text(v, i, " " + fmt(v), va="center", fontsize=8, color="#4B5675")
    return _png(fig)


def mpl_forecast(s: pd.Series, f: pd.DataFrame, metric: str) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(s.index, s.values, color=PALETTE[0], linewidth=2.2, label="History")
    ax.fill_between(f["Period"], f["Lower"], f["Upper"], color=PALETTE[1], alpha=0.18, label="95% range")
    ax.plot([s.index[-1]] + list(f["Period"]), [s.values[-1]] + list(f["Forecast"]), color=PALETTE[1], linewidth=2.4, linestyle="--", marker="o", markersize=3.5, label="Forecast")
    ax.set_title(f"{metric} forecast", loc="left", fontsize=11, fontweight="bold", color="#1B2447")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    _mpl_style(ax)
    fig.autofmt_xdate()
    return _png(fig)


def build_pdf(title: str, author: str, d: pd.DataFrame, m: dict, insights: list[dict], recs: list[str], kpis: list[tuple[str, str]], ma: int) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    NAVY, BLUE, MUTED, LIGHT = colors.HexColor("#1B2447"), colors.HexColor("#4F6FE8"), colors.HexColor("#6B7593"), colors.HexColor("#F3F5FB")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=colors.HexColor("#2A3350"), alignment=TA_LEFT)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=NAVY, spaceBefore=14, spaceAfter=6)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=MUTED)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=0, spaceAfter=4)
    banner_t = ParagraphStyle("bt", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=colors.white)
    banner_s = ParagraphStyle("bs", parent=body, fontSize=10, leading=14, textColor=colors.HexColor("#C9D3F0"))

    metric, agg, code = m["metric"], m["agg"], m["code"]
    period = PERIOD_WORD.get(code, "period")
    story = []
    width = 17 * cm

    banner = Table(
        [[Paragraph(xml_escape(title), banner_t)],
         [Paragraph(xml_escape(f"Prepared by {author}  |  {datetime.now():%d %B %Y}  |  Metric: {metric}"), banner_s)]],
        colWidths=[width],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 16), ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (0, 0), 20), ("BOTTOMPADDING", (0, 1), (0, 1), 18),
    ]))
    story += [banner, Spacer(1, 12)]

    # KPI strip
    cells_l = [Paragraph(f'<font color="#6B7593" size="7">{xml_escape(k.upper())}</font>', body) for k, _ in kpis]
    cells_v = [Paragraph(f'<font name="Helvetica-Bold" size="14" color="#1B2447">{xml_escape(v)}</font>', body) for _, v in kpis]
    kt = Table([cells_l, cells_v], colWidths=[width / len(kpis)] * len(kpis))
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDE2F0")),
        ("LINEAFTER", (0, 0), (-2, -1), 0.5, colors.HexColor("#DDE2F0")), ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 9), ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [kt]

    story += [Paragraph("Executive summary", h1)]
    for it in insights[:4]:
        story.append(Paragraph(f"<b>{xml_escape(it['title'])}:</b> {md_to_rl(it['text'])}", bullet, bulletText="•"))

    if m.get("s") is not None and len(m["s"]) >= 2:
        story += [Paragraph("Performance over time", h1), Image(io.BytesIO(mpl_trend(m["s"], metric, ma)), width=width, height=width * 0.38)]
        if m.get("partial"):
            story.append(Paragraph(f"Note: the last {period} is still in progress; it is excluded from growth and forecast calculations.", small))
    for dim in m["dims"][:1]:
        g = group_table(d, dim, metric, agg)
        if len(g) >= 2:
            img = mpl_bar(g, dim, metric)
            story += [Paragraph(f"Breakdown by {xml_escape(dim)}", h1), Image(io.BytesIO(img), width=width * 0.92, height=width * 0.92 * (max(2.6, 0.38 * min(len(g), 10) + 0.9) / 9))]

    story.append(Paragraph("Key insights", h1))
    for it in insights[4:]:
        story.append(Paragraph(f"<b>{xml_escape(it['title'])}:</b> {md_to_rl(it['text'])}", bullet, bulletText="•"))

    fc = m.get("fc")
    if fc is not None and m.get("s_cmp") is not None:
        f = fc["forecast"]
        block = [Paragraph("Sales forecast", h1), Image(io.BytesIO(mpl_forecast(m["s_cmp"], f, metric)), width=width, height=width * 0.38)]
        rows = [["Period", "Forecast", "Lower (95%)", "Upper (95%)"]] + [[plabel(r.Period, code), fmt(r.Forecast), fmt(r.Lower), fmt(r.Upper)] for r in f.head(12).itertuples()]
        ft = Table(rows, colWidths=[width * 0.31, width * 0.23, width * 0.23, width * 0.23])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE2F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        best = fc["metrics"][fc["metrics"]["Model"] == fc["best"]].iloc[0]
        block += [Spacer(1, 6), ft, Spacer(1, 6), Paragraph(
            f"Model selected by back-testing on the last {fc['test']} {period}s: <b>{xml_escape(fc['best'])}</b> "
            f"(MAE {fmt(best['MAE'])}, RMSE {fmt(best['RMSE'])}). Forecasts are estimates; the shaded band shows a 95% range based on back-test error.", small)]
        story.append(KeepTogether(block))

    story.append(Paragraph("Recommendations", h1))
    for i, r in enumerate(recs, 1):
        story.append(Paragraph(xml_escape(r), bullet, bulletText=f"{i}."))

    cs = m.get("cstats")
    if cs:
        story += [Paragraph("Data preparation summary", h1)]
        rows = [["Rows (raw -> clean)", f"{cs['rows_before']:,} -> {cs['rows_after']:,}"], ["Duplicates removed", f"{cs['dupes']:,}"],
                ["Missing values filled", f"{cs['missing_filled']:,}"], ["Extreme outliers handled", f"{cs['outliers_total']:,}"],
                ["Columns analysed", f"{cs['cols_after']}"]]
        dt = Table(rows, colWidths=[width * 0.5, width * 0.5])
        dt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT]),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDE2F0")), ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        story.append(dt)
        for line in m.get("clog", [])[:10]:
            story.append(Paragraph(f"• {xml_escape(line)}", small))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(2 * cm, 1.2 * cm, f"{title}  -  generated by {APP_NAME}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc_.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm, title=title, author=author)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------------------
CSS = """
<style>
.block-container{padding-top:1.3rem;max-width:1400px}
header[data-testid="stHeader"]{background:transparent}
.hero{background:linear-gradient(135deg,#1B2447 0%,#23397A 55%,#0F766E 130%);border-radius:20px;padding:26px 32px;border:1px solid rgba(255,255,255,.08);margin-bottom:18px}
.hero h1{margin:0;font-size:1.85rem;font-weight:750;color:#F4F7FF;letter-spacing:-.01em}
.hero p{margin:6px 0 0;color:#B9C6EA;font-size:.98rem}
.pill{display:inline-block;padding:3px 11px;margin:10px 6px 0 0;border-radius:999px;background:rgba(255,255,255,.10);color:#DCE5FF;font-size:.76rem;border:1px solid rgba(255,255,255,.10)}
.kpi{background:#131A2E;border:1px solid rgba(255,255,255,.07);border-radius:16px;padding:16px 18px;height:100%;min-height:112px}
.kpi .label{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:#8FA0C8;font-weight:600}
.kpi .value{font-size:1.75rem;font-weight:720;color:#F2F5FF;margin-top:4px;line-height:1.15}
.kpi .sub{font-size:.78rem;color:#8FA0C8;margin-top:4px}
.kpi .delta{font-size:.8rem;font-weight:600;margin-top:5px}
.kpi .delta.up{color:#22D3A6}.kpi .delta.down{color:#FF6B8A}
.insight{background:#131A2E;border:1px solid rgba(255,255,255,.07);border-left:4px solid #6C8CFF;border-radius:14px;padding:14px 18px;margin-bottom:12px}
.insight.good{border-left-color:#22D3A6}.insight.warn{border-left-color:#F5A524}.insight.bad{border-left-color:#FF6B8A}
.insight .t{font-weight:650;color:#F2F5FF;font-size:.95rem;margin-bottom:3px}
.insight .b{color:#C3CDEB;font-size:.92rem;line-height:1.5}
.rec{background:rgba(108,140,255,.08);border:1px dashed rgba(108,140,255,.35);border-radius:12px;padding:10px 16px;margin-bottom:8px;color:#D5DDF5;font-size:.92rem}
.step{background:#131A2E;border:1px solid rgba(255,255,255,.07);border-radius:16px;padding:18px 20px;height:100%}
.step .n{font-size:1.5rem}.step .h{font-weight:650;color:#F2F5FF;margin:4px 0}.step .d{color:#9FB0D8;font-size:.87rem;line-height:1.45}
div[data-testid="stTabs"] button[role="tab"]{font-weight:600;padding:10px 16px}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600}
section[data-testid="stSidebar"]{border-right:1px solid rgba(255,255,255,.06)}
.small-note{color:#8FA0C8;font-size:.8rem}
</style>
"""


def kpi(label: str, value: str, delta: float | None = None, sub: str = "") -> None:
    dh = ""
    if delta is not None and not (isinstance(delta, float) and (math.isnan(delta) or math.isinf(delta))):
        cls = "up" if delta >= 0 else "down"
        arrow = "▲" if delta >= 0 else "▼"
        dh = f'<div class="delta {cls}">{arrow} {abs(delta):.1f}% vs previous period</div>'
    sb = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="kpi"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div>{dh}{sb}</div>', unsafe_allow_html=True)


def insight_card(it: dict) -> None:
    st.markdown(
        f'<div class="insight {it["tone"]}"><div class="t">{it["icon"]} {html.escape(it["title"])}</div><div class="b">{md_inline(it["text"])}</div></div>',
        unsafe_allow_html=True,
    )


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def show_df(df: pd.DataFrame, height: int | None = None) -> None:
    kwargs = {"height": int(height)} if height else {}
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def get_secret_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        return ""


def landing() -> None:
    st.markdown(
        f'<div class="hero"><h1>📊 {APP_NAME}</h1><p>Turn any sales or business spreadsheet into a clean dashboard, trends, forecasts and an executive PDF - in seconds.</p>'
        '<span class="pill">CSV / Excel</span><span class="pill">Auto data cleaning</span><span class="pill">Interactive dashboard</span>'
        '<span class="pill">Sales prediction</span><span class="pill">Ask in plain English</span><span class="pill">PDF report</span></div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("📁", "1. Upload", "Drop a CSV or Excel file in the sidebar, or load the built-in sample dataset."),
        ("🧹", "2. Auto-clean", "Types, dates, currency text, duplicates, missing values and outliers are handled for you."),
        ("📈", "3. Explore", "Dashboard, trend analysis, seasonality and anomaly detection with global filters."),
        ("🔮", "4. Predict", "Multiple models are back-tested and the most accurate one produces your forecast."),
        ("💬", "5. Ask & export", "Ask questions in plain English and download a polished PDF report."),
    ]
    cols = st.columns(5)
    for c, (i, h, dsc) in zip(cols, steps):
        with c:
            st.markdown(f'<div class="step"><div class="n">{i}</div><div class="h">{h}</div><div class="d">{dsc}</div></div>', unsafe_allow_html=True)
    st.write("")
    a, b, _ = st.columns([1.2, 1.2, 3])
    if a.button("🚀 Load sample dataset", type="primary", width="stretch"):
        st.session_state["use_sample"] = True
        st.rerun()
    b.download_button("⬇️ Sample CSV", make_sample().to_csv(index=False).encode(), "sample_sales_data.csv", "text/csv", width="stretch")
    st.caption("Your data never leaves this app unless you enable the optional Gemini features.")


# --------------------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="📊", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    # ------------------------------ sidebar: data -------------------------------------
    with st.sidebar:
        st.markdown("## 📊 Analytics Assistant")
        st.caption("Upload → clean → explore → predict → report")
        up = st.file_uploader("Upload CSV or Excel", type=["csv", "tsv", "xlsx", "xls"], help="Up to 200 MB")
        sheet = None
        if up is not None and up.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = pd.ExcelFile(io.BytesIO(up.getvalue())).sheet_names
                if len(sheets) > 1:
                    sheet = st.selectbox("Worksheet", sheets)
            except Exception as exc:
                st.error(f"Could not open the workbook: {exc}")
        c1, c2 = st.columns(2)
        if c1.button("Use sample data", width="stretch"):
            st.session_state["use_sample"] = True
        if c2.button("Clear", width="stretch"):
            st.session_state["use_sample"] = False
            st.session_state.pop("chat", None)
            st.session_state.pop("pdf_bytes", None)

    raw = None
    source_label = ""
    if up is not None:
        try:
            raw = read_upload(up.name, up.getvalue(), sheet)
            source_label = up.name
        except Exception as exc:
            st.error(f"Could not read that file: {exc}")
            st.stop()
    elif st.session_state.get("use_sample"):
        raw = make_sample()
        source_label = "Sample sales dataset"

    if raw is None:
        landing()
        st.stop()
    if raw.shape[0] < 5 or raw.shape[1] < 2:
        st.error("The file needs at least 5 rows and 2 columns to analyse.")
        st.stop()

    # reset per-dataset state when the data source changes
    dsig = f"{source_label}|{raw.shape}|{hash(tuple(map(str, raw.columns)))}"
    if st.session_state.get("dsig") != dsig:
        for key in ("chat", "pdf_bytes", "gem_summary", "pending_q"):
            st.session_state.pop(key, None)
        st.session_state["dsig"] = dsig

    # ------------------------------ sidebar: cleaning ---------------------------------
    with st.sidebar:
        with st.expander("🧹 Cleaning options", expanded=False):
            drop_dupes = st.checkbox("Remove duplicate rows", value=True)
            missing_label = st.selectbox("Missing values", ["Smart fill (median / 'Unknown')", "Drop rows", "Leave as is"])
            out_label = st.selectbox("Extreme outliers", ["Cap to limits", "Remove rows", "Keep (flag only)"])
    missing_mode = {"Smart fill (median / 'Unknown')": "smart", "Drop rows": "drop", "Leave as is": "keep"}[missing_label]
    out_mode = {"Cap to limits": "cap", "Remove rows": "remove", "Keep (flag only)": "keep"}[out_label]
    d, clog, cstats = clean_data(raw, drop_dupes, missing_mode, out_mode)

    date_cols, num_cols, cat_cols = detect_roles(d)
    if not num_cols:
        st.error("No numeric columns were found after cleaning, so there is nothing to analyse. Check that your numbers are not stored as text with symbols.")
        st.dataframe(d.head(50), width="stretch")
        st.stop()

    # ------------------------------ sidebar: mapping ----------------------------------
    with st.sidebar:
        with st.expander("🧭 Column mapping", expanded=False):
            default_date = next((c for c in date_cols if "date" in c.lower()), date_cols[0] if date_cols else None)
            date_opts = ["(none)"] + date_cols
            date_sel = st.selectbox("Date column", date_opts, index=date_opts.index(default_date) if default_date else 0)
            date_col = None if date_sel == "(none)" else date_sel
            metric = st.selectbox("Metric to analyse", num_cols, index=num_cols.index(guess_metric(num_cols)))
            agg_label = st.radio("Aggregate as", ["Sum", "Average"], horizontal=True)
            agg = {"Sum": "sum", "Average": "mean"}[agg_label]
            dims = st.multiselect("Category columns", cat_cols, default=cat_cols[:6])
            gran = st.selectbox("Time granularity", list(FREQ_LABELS), index=0)
        with st.expander("🔎 Filters", expanded=False):
            fdf = d
            if date_col:
                dmin, dmax = d[date_col].min().date(), d[date_col].max().date()
                if dmin < dmax:
                    rng = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
                    if isinstance(rng, (tuple, list)) and len(rng) == 2:
                        fdf = fdf[(fdf[date_col] >= pd.Timestamp(rng[0])) & (fdf[date_col] < pd.Timestamp(rng[1]) + pd.Timedelta(days=1))]
            for c in dims[:4]:
                opts = sorted(d[c].dropna().astype(str).unique())
                sel = st.multiselect(c, opts, default=opts, key=f"flt_{dsig}_{c}_{len(opts)}")
                if len(sel) < len(opts):
                    fdf = fdf[fdf[c].astype(str).isin(sel)]
        with st.expander("🔮 Forecast", expanded=False):
            horizon = st.slider("Periods to forecast", 1, 36, 6)
            ma_window = st.slider("Moving average window", 1, 12, 3)
        with st.expander("✨ Gemini (optional)", expanded=False):
            gem_key = st.text_input("Gemini API key", value=get_secret_key(), type="password", help="Or set the GEMINI_API_KEY environment variable.")
            gem_model = st.text_input("Model", value=GEMINI_DEFAULT_MODEL)
            st.caption("Adds an AI-written narrative and smarter answers. Everything else works without it.")

    if fdf.empty:
        st.warning("The current filters leave no rows. Widen the date range or select more categories in the sidebar.")
        st.stop()

    # ------------------------------ analytics -------------------------------------------
    code = FREQ_LABELS[gran] or (auto_freq(fdf, date_col) if date_col else "M")
    s_full = s_cmp = None
    partial = False
    ts = fc = None
    seasonality = (None, None)
    if date_col:
        s_full, s_cmp, partial = series_bundle(fdf, date_col, metric, agg, code)
        ts = trend_stats(s_cmp)
        fc = run_forecast(s_cmp, code, horizon)
        seasonality = seasonality_tables(fdf, date_col, metric, agg)
    m = {
        "metric": metric, "agg": agg, "code": code, "date_col": date_col, "dims": dims, "nums": num_cols,
        "s": s_full, "s_cmp": s_cmp, "partial": partial, "ts": ts, "fc": fc, "seasonality": seasonality,
        "cstats": cstats, "clog": clog,
    }
    insights = build_insights(fdf, m)
    recs = build_recommendations(fdf, m)
    wsig = str(abs(hash((dsig, tuple(dims), tuple(num_cols), metric))) % 10**8)
    agg_word = "Total" if agg == "sum" else "Average"
    total_val = fdf[metric].sum() if agg == "sum" else fdf[metric].mean()

    # ------------------------------ header ---------------------------------------------------
    span = f" · {fdf[date_col].min():%d %b %Y} → {fdf[date_col].max():%d %b %Y}" if date_col else ""
    st.markdown(
        f'<div class="hero"><h1>📊 {APP_NAME}</h1><p>{html.escape(source_label)} · {len(fdf):,} records · {fdf.shape[1]} columns{span}</p>'
        f'<span class="pill">Metric: {html.escape(metric)}</span><span class="pill">{agg_word}</span>'
        f'<span class="pill">Granularity: {PERIOD_WORD[code]}</span>'
        + (f'<span class="pill">Cleaned: {cstats["dupes"]} duplicates · {cstats["missing_filled"]} filled · {cstats["outliers_total"]} outliers</span>')
        + "</div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["📈 Dashboard", "🔍 Trends", "🔮 Forecast", "✨ AI Insights", "💬 Ask Your Data", "🧹 Data & Cleaning", "📄 Report"])

    # ================================ DASHBOARD ===========================================
    with tabs[0]:
        k = st.columns(5)
        with k[0]:
            kpi(f"{agg_word} {metric}", fmt(total_val), sub=f"{len(fdf):,} records")
        with k[1]:
            kpi(f"Avg per record", fmt(fdf[metric].mean()), sub=f"median {fmt(fdf[metric].median())}")
        with k[2]:
            if ts:
                kpi(f"Latest {PERIOD_WORD[code]}", fmt(ts["latest"]), delta=ts["latest_pct"], sub=plabel(s_cmp.index[-1], code))
            else:
                kpi("Max record", fmt(fdf[metric].max()), sub="single largest value")
        with k[3]:
            if dims:
                g0 = group_table(fdf, dims[0], metric, agg)
                kpi(f"Top {dims[0]}", str(g0.iloc[0][dims[0]]), sub=f"{fmt(g0.iloc[0][metric])}" + (f" · {g0.iloc[0]['Share %']:.0f}% share" if agg == "sum" else ""))
            else:
                kpi("Columns", f"{fdf.shape[1]}", sub="no category columns detected")
        with k[4]:
            if ts:
                kpi("Trend", ts["direction"], sub=f"{ts['rel']:+.1f}% over window · R² {ts['r2']:.2f}")
            else:
                kpi("Categories", f"{len(dims)}", sub="category columns")
        st.write("")

        if s_full is not None and len(s_full) >= 2:
            left, right = st.columns([2.1, 1])
            with left:
                fig = trend_figure(s_full, metric, ma_window, partial, code=code)
                fig.update_layout(title=f"{metric} over time ({PERIOD_WORD[code]}ly)")
                show(fig)
            with right:
                if dims:
                    dsel = st.selectbox("Share by", dims, key=f"donut_{wsig}", label_visibility="collapsed")
                    g = group_table(fdf, dsel, metric, agg)
                    if len(g) > 8:
                        g = pd.concat([g.head(7), pd.DataFrame({dsel: ["Other"], metric: [g.iloc[7:][metric].sum()]})], ignore_index=True)
                    fig = px.pie(g, names=dsel, values=metric, hole=0.62, title=f"{metric} share by {dsel}")
                    fig.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color="#0B1020", width=2)))
                    show(_themed(fig, h=400, legend=True))
                else:
                    st.info("No category columns detected for a share chart.")

        r2a, r2b = st.columns(2)
        with r2a:
            if dims:
                dsel2 = st.selectbox("Top values of", dims, key=f"bar_{wsig}")
                topn = st.slider("How many", 3, 20, 8, key=f"barn_{wsig}")
                g = group_table(fdf, dsel2, metric, agg).head(topn).iloc[::-1]
                fig = px.bar(g, x=metric, y=dsel2, orientation="h", title=f"Top {len(g)} {dsel2} by {metric}", text=g[metric].map(fmt))
                fig.update_traces(marker_color=PALETTE[0], textposition="outside", cliponaxis=False)
                show(_themed(fig, h=max(340, 36 * len(g) + 110)))
            else:
                st.info("Select category columns in the sidebar (Column mapping) to see breakdown charts.")
        with r2b:
            hist_col = st.selectbox("Distribution of", num_cols, index=num_cols.index(metric), key=f"hist_{wsig}")
            fig = px.histogram(fdf, x=hist_col, nbins=40, marginal="box", title=f"Distribution of {hist_col}")
            fig.update_traces(marker_color=PALETTE[4])
            show(_themed(fig, h=max(340, 36 * (min(topn, 20) if dims else 8) + 110)))

        r3a, r3b = st.columns(2)
        with r3a:
            if len(num_cols) >= 2:
                cn = num_cols[:10]
                corr = fdf[cn].corr(numeric_only=True)
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Correlation heatmap")
                show(_themed(fig, h=420))
            else:
                st.info("At least two numeric columns are needed for a correlation heatmap.")
        with r3b:
            mt, wt = seasonality
            if mt is not None:
                fig = px.bar(mt, x="Month", y="Index", title="Seasonality - average month vs 100 baseline", color="Index", color_continuous_scale=["#FF6B8A", "#2A3560", "#22D3A6"], color_continuous_midpoint=100)
                fig.update_layout(coloraxis_showscale=False)
                fig.add_hline(y=100, line_dash="dot", line_color="#94A3B8")
                show(_themed(fig, h=420))
            elif wt is not None:
                fig = px.bar(wt, x="Day", y="Index", title="Weekday pattern - vs 100 baseline")
                show(_themed(fig, h=420))
            elif dims and len(dims) >= 2:
                a, b = dims[0], dims[1]
                pv = fdf.pivot_table(index=a, columns=b, values=metric, aggfunc=agg)
                fig = px.imshow(pv, text_auto=".2s", aspect="auto", color_continuous_scale="Blues", title=f"{metric}: {a} × {b}")
                show(_themed(fig, h=420))
            else:
                st.info("Not enough history for a seasonality view.")

    # ================================ TRENDS ==============================================
    with tabs[1]:
        if not date_col or s_full is None or ts is None:
            st.info("Trend analysis needs a date column with at least 3 periods of data. Pick a date column in the sidebar (Column mapping).")
        else:
            k = st.columns(4)
            with k[0]:
                kpi("Direction", ts["direction"], sub=f"{ts['rel']:+.1f}% across window")
            with k[1]:
                kpi("Trend strength (R²)", f"{ts['r2']:.2f}", sub="1.00 = perfectly linear")
            with k[2]:
                kpi(f"Avg change / {PERIOD_WORD[code]}", fmt(ts["slope"]), sub="linear slope")
            with k[3]:
                kpi("Volatility (CV)", f"{ts['cv']:.0f}%" if not math.isnan(ts["cv"]) else "n/a", sub="std dev ÷ mean")
            st.write("")
            an = find_anomalies(s_cmp, ts)
            fig = trend_figure(s_full, metric, ma_window, partial, an, code)
            fig.update_layout(title=f"{metric}: trend, moving average and anomalies")
            show(fig)
            if partial:
                st.caption(f"The hollow marker is the current {PERIOD_WORD[code]}, which is still in progress and excluded from growth calculations.")

            c1, c2 = st.columns(2)
            with c1:
                chg = s_full.pct_change().replace([np.inf, -np.inf], np.nan) * 100
                cdf = pd.DataFrame({"Period": s_full.index, "Change %": chg.values}).dropna()
                cdf["Direction"] = np.where(cdf["Change %"] >= 0, "Growth", "Decline")
                fig = px.bar(cdf, x="Period", y="Change %", color="Direction", color_discrete_map={"Growth": "#22D3A6", "Decline": "#FF6B8A"}, title=f"{PERIOD_WORD[code].capitalize()}-over-{PERIOD_WORD[code]} change (%)")
                show(_themed(fig, h=360))
            with c2:
                mt, wt = seasonality
                if mt is not None:
                    fig = px.line(mt, x="Month", y="Value", markers=True, title=f"Average {metric} by calendar month")
                    show(_themed(fig, h=360))
                elif wt is not None:
                    fig = px.bar(wt, x="Day", y="Value", title=f"Average {metric} by weekday")
                    show(_themed(fig, h=360))
                else:
                    st.info("Not enough history to show seasonality.")
            if wt is not None and seasonality[0] is not None:
                fig = px.bar(wt, x="Day", y="Value", title=f"Average {metric} by weekday", color="Index", color_continuous_scale=["#FF6B8A", "#2A3560", "#22D3A6"], color_continuous_midpoint=100)
                fig.update_layout(coloraxis_showscale=False)
                show(_themed(fig, h=320))

            st.subheader("Anomalies")
            if len(an):
                a2 = an.copy()
                a2["Period"] = a2["Period"].map(lambda x: plabel(x, code))
                a2["Value"] = a2["Value"].round(2)
                show_df(a2)
            else:
                st.success("No unusual periods detected - values stay close to the trend.")
            with st.expander("Time series table"):
                tdf = pd.DataFrame({"Period": s_full.index, metric: s_full.values.round(2)})
                show_df(tdf, height=300)
                st.download_button("Download series CSV", tdf.to_csv(index=False).encode(), "time_series.csv", "text/csv")

    # ================================ FORECAST ============================================
    with tabs[2]:
        if not date_col or s_cmp is None:
            st.info("Sales prediction needs a date column. Choose one in the sidebar (Column mapping).")
        elif fc is None:
            st.warning(f"At least 8 complete {PERIOD_WORD[code]}s of history are needed to forecast reliably (you have {len(s_cmp)}). Try a finer time granularity in the sidebar.")
        else:
            f = fc["forecast"]
            nxt = float(f["Forecast"].iloc[0])
            chg = (nxt - ts["latest"]) / abs(ts["latest"]) * 100 if ts and ts["latest"] else float("nan")
            k = st.columns(4)
            with k[0]:
                kpi(f"Next {PERIOD_WORD[code]}", fmt(nxt), delta=chg, sub=plabel(f["Period"].iloc[0], code))
            with k[1]:
                kpi(f"Next {len(f)} {PERIOD_WORD[code]}s", fmt(f["Forecast"].sum()), sub="total projected")
            with k[2]:
                bm = fc["metrics"][fc["metrics"]["Model"] == fc["best"]].iloc[0]
                kpi("Best model", fc["best"], sub=f"RMSE {fmt(bm['RMSE'])}")
            with k[3]:
                kpi("Back-test error", f"{bm['MAPE %']:.1f}%" if not math.isnan(bm["MAPE %"]) else "n/a", sub=f"MAPE on last {fc['test']} {PERIOD_WORD[code]}s")
            st.write("")
            fig = forecast_figure(s_cmp, f, metric)
            show(fig)
            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.subheader("Forecast table")
                ftab = f.copy()
                ftab["Period"] = ftab["Period"].map(lambda x: plabel(x, code))
                show_df(ftab.round(2), height=320)
                st.download_button("⬇️ Download forecast CSV", f.round(2).to_csv(index=False).encode(), "forecast.csv", "text/csv")
            with c2:
                st.subheader("Model comparison")
                mt2 = fc["metrics"].copy()
                mt2["MAE"] = mt2["MAE"].round(2)
                mt2["RMSE"] = mt2["RMSE"].round(2)
                mt2["MAPE %"] = mt2["MAPE %"].round(1)
                show_df(mt2, height=220)
                st.caption(
                    f"Models are trained on all but the last {fc['test']} {PERIOD_WORD[code]}s and scored on those held-out periods. "
                    "The lowest-RMSE model is refit on the full history to produce the forecast; the shaded band is ±1.96 × its back-test RMSE. "
                    "'Naive' is only a reference baseline."
                )

    # ================================ AI INSIGHTS ===========================================
    with tabs[3]:
        left, right = st.columns([1.5, 1])
        with left:
            st.subheader("Automated insights")
            for it in insights:
                insight_card(it)
        with right:
            st.subheader("Recommended actions")
            for r in recs:
                st.markdown(f'<div class="rec">👉 {html.escape(r)}</div>', unsafe_allow_html=True)
            st.subheader("AI executive summary")
            if not gem_key:
                st.info("Add a Gemini API key in the sidebar (✨ Gemini) to generate a written executive summary. All insights on the left work without it.")
            else:
                if st.button("✨ Generate with Gemini", type="primary", width="stretch"):
                    with st.spinner("Writing summary..."):
                        try:
                            prompt = (
                                "You are a senior business analyst. Using ONLY the facts below, write: (1) an executive summary of at most 150 words, "
                                "(2) three key risks, (3) three concrete recommendations. Use short bullet points, do not invent numbers.\n\n" + build_context(fdf, m, insights)
                            )
                            st.session_state["gem_summary"] = call_gemini(prompt, gem_key, gem_model)
                        except Exception as exc:
                            st.session_state["gem_summary"] = ""
                            st.error(str(exc))
                if st.session_state.get("gem_summary"):
                    st.markdown(st.session_state["gem_summary"])

    # ================================ ASK YOUR DATA =========================================
    with tabs[4]:
        st.subheader("Ask your data in plain English")
        st.caption("Examples: total revenue · top 5 products by revenue · monthly sales in 2024 · which region has the lowest profit · average discount by category · forecast next 3 months · correlation between quantity and revenue")
        qctx = {"date_col": date_col, "metric": metric, "agg": agg, "nums": num_cols, "dims_all": cat_cols, "code": code}
        samples = [f"What is the total {metric}?", f"Top 5 {dims[0]}s by {metric}" if dims else f"Summary of {metric}"]
        if date_col:
            samples += [f"Monthly {metric}", "Forecast next 3 months"]
        if dims and date_col:
            samples.append(f"Which {dims[0]} is lowest?")
        cols = st.columns(len(samples))
        for c, sq in zip(cols, samples):
            if c.button(sq, key=f"sq_{sq}", width="stretch"):
                st.session_state["pending_q"] = sq
        use_gem = False
        if gem_key:
            use_gem = st.checkbox("Add Gemini commentary to answers", value=False)
        if "chat" not in st.session_state:
            st.session_state["chat"] = []
        typed = st.chat_input("Ask a question about your data...")
        question = typed or st.session_state.pop("pending_q", None)
        if question:
            try:
                res = answer_query(question, fdf, qctx)
            except Exception as exc:
                res = {"text": f"Sorry, I could not work that out ({exc}). Try rephrasing, e.g. 'top 5 {dims[0] if dims else 'items'} by {metric}'.", "table": None, "fig": None, "interp": ""}
            if use_gem:
                try:
                    tbl = res["table"].head(15).to_csv(index=False) if isinstance(res.get("table"), pd.DataFrame) else ""
                    prompt = (
                        "You are a business analyst. Answer the user's question in at most 4 sentences using ONLY the data facts and computed result below.\n\n"
                        f"Question: {question}\n\nComputed result: {strip_md(res['text'])}\n{tbl}\n\nData facts:\n{build_context(fdf, m, insights)}"
                    )
                    res["gemini"] = call_gemini(prompt, gem_key, gem_model)
                except Exception as exc:
                    res["gemini"] = f"(Gemini unavailable: {exc})"
            st.session_state["chat"].append({"q": question, "r": res})
        if not st.session_state["chat"]:
            st.info("Ask a question above or tap one of the suggestions to get started.")
        for item in reversed(st.session_state["chat"][-8:]):
            with st.chat_message("user"):
                st.write(item["q"])
            with st.chat_message("assistant"):
                r = item["r"]
                st.markdown(r["text"])
                if r.get("gemini"):
                    st.markdown(f"**✨ Gemini:** {r['gemini']}")
                if r.get("fig") is not None:
                    show(r["fig"])
                if isinstance(r.get("table"), pd.DataFrame):
                    show_df(r["table"], height=min(360, 38 * (len(r["table"]) + 1)))
                if r.get("interp"):
                    st.caption("Interpreted as → " + r["interp"])

    # ================================ DATA & CLEANING ========================================
    with tabs[5]:
        st.subheader("Data cleaning report")
        k = st.columns(5)
        with k[0]:
            kpi("Rows", f"{cstats['rows_after']:,}", sub=f"from {cstats['rows_before']:,} raw")
        with k[1]:
            kpi("Duplicates removed", f"{cstats['dupes']:,}")
        with k[2]:
            kpi("Missing values", f"{cstats['missing_before']:,}", sub=f"{cstats['missing_filled']:,} filled")
        with k[3]:
            kpi("Extreme outliers", f"{cstats['outliers_total']:,}", sub=out_label.lower())
        with k[4]:
            kpi("Columns", f"{cstats['cols_after']}", sub=f"{len(num_cols)} numeric · {len(cat_cols)} category · {len(date_cols)} date")
        st.write("")
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("**What was done**")
            for line in clog:
                st.markdown(f"- {line}")
        with c2:
            st.markdown("**Column profile**")
            prof = pd.DataFrame({
                "Column": d.columns,
                "Type": ["date" if c in date_cols else "number" if c in num_cols else "category" if c in cat_cols else "text/id" for c in d.columns],
                "Non-null": [int(d[c].notna().sum()) for c in d.columns],
                "Unique": [int(d[c].nunique()) for c in d.columns],
                "Example": [str(d[c].dropna().iloc[0]) if d[c].notna().any() else "" for c in d.columns],
            })
            show_df(prof, height=320)
        st.markdown("**Cleaned data preview** (current filters applied)")
        show_df(fdf.head(300), height=340)
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download cleaned CSV", fdf.to_csv(index=False).encode(), "cleaned_data.csv", "text/csv", width="stretch")
        with st.expander("Show raw data (first 200 rows)"):
            show_df(raw.head(200), height=300)

    # ================================ REPORT ===================================================
    with tabs[6]:
        st.subheader("PDF report generator")
        st.caption("Creates an executive report with KPIs, charts, insights, forecast, recommendations and a data preparation summary.")
        c1, c2 = st.columns(2)
        title = c1.text_input("Report title", value="Business Analytics Report")
        author = c2.text_input("Prepared by", value="AI Business Analytics Assistant")
        if st.button("📄 Generate PDF report", type="primary"):
            with st.spinner("Building your report..."):
                try:
                    kp = [(f"{agg_word} {metric}", fmt(total_val)), ("Records", f"{len(fdf):,}"), ("Avg per record", fmt(fdf[metric].mean()))]
                    if ts:
                        kp.append((f"Latest {PERIOD_WORD[code]} vs prev.", pct_text(ts["latest_pct"])))
                        kp.append(("Trend", ts["direction"]))
                    else:
                        kp.append(("Max record", fmt(fdf[metric].max())))
                    st.session_state["pdf_bytes"] = build_pdf(title.strip() or "Business Analytics Report", author.strip() or "Analyst", fdf, m, insights, recs, kp, ma_window)
                except Exception as exc:
                    st.session_state.pop("pdf_bytes", None)
                    st.error(f"Could not build the PDF: {exc}")
        if st.session_state.get("pdf_bytes"):
            st.success("Your report is ready.")
            st.download_button("⬇️ Download PDF", st.session_state["pdf_bytes"], f"business_report_{datetime.now():%Y%m%d}.pdf", "application/pdf", type="primary")
            st.caption("The report reflects the filters and settings that were active when you clicked Generate.")


if __name__ == "__main__":
    main()
