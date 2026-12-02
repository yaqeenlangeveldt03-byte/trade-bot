#!/usr/bin/env python3
"""
Trade Alert Bot: NASDAQ 100 + Gold (XAUUSD)

Scans the market, scores a setup (trend, momentum, news, upcoming events),
and sends you a Telegram alert with: BUY/SELL, why, when to enter, risk level,
Stop Loss and Take Profits, plus the news behind it.

Install:   pip install yfinance pandas numpy requests
Run once:  python trade_alert_bot.py --once
Run 24/7:  python trade_alert_bot.py

Notifications (all free): Telegram, ntfy.sh, or Discord. Set any one (or several).
Telegram setup (2 minutes):
  1. In Telegram, message @BotFather -> /newbot -> copy the token.
  2. Message your new bot once, then open
     https://api.telegram.org/bot<TOKEN>/getUpdates and copy "chat":{"id":...}
  3. export TELEGRAM_TOKEN="..."  TELEGRAM_CHAT_ID="..."
Optional: ACCOUNT_BALANCE=1000  RISK_PCT=1  CHECK_MINUTES=15

NOT financial advice. Signals are rule-based and can lose. Paper trade first.
"""

import os
import sys
import json
import time
import signal
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo
from urllib.parse import quote
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
import yfinance as yf

def load_env(name=".env"):
    """Tiny .env reader (no extra dependency). Real environment variables win."""
    p = Path(__file__).resolve().with_name(name)
    if not p.exists():
        return
    if os.name == "posix" and (p.stat().st_mode & 0o077):
        print(f"WARNING: {p} is readable by other users. Run: chmod 600 {p}")
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()

# ----------------------------- CONFIG ---------------------------------------

LOCAL_TZ = ZoneInfo(os.getenv("LOCAL_TZ", "Africa/Johannesburg"))  # your time zone
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")               # free alternative: ntfy.sh
DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "") # free alternative: Discord
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "1000"))
RISK_PCT = float(os.getenv("RISK_PCT", "1"))            # % of account risked per trade
CHECK_MINUTES = int(os.getenv("CHECK_MINUTES", "15"))
COOLDOWN_HOURS = 4                                       # don't repeat same-direction alert
MIN_SCORE = 4                                            # out of 7; higher = fewer, stronger signals
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent))
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = DATA_DIR / "bot_state.json"
LOG_FILE = DATA_DIR / "bot.log"

# Data comes from futures (free via Yahoo). Your broker's spot price will differ
# slightly. Set the offset = (your broker price - futures price) to shift levels.
ASSETS = {
    "NASDAQ 100": {
        "ticker": "NQ=F", "kind": "index", "sessions": ["NY"], "offset": 0.0,
        "news_q": "Nasdaq OR \"Nasdaq 100\" OR \"tech stocks\" OR \"Federal Reserve\"",
    },
    "GOLD (XAUUSD)": {
        "ticker": "GC=F", "kind": "gold", "sessions": ["LONDON", "NY"], "offset": 0.0,
        "news_q": "gold price OR XAUUSD OR \"Federal Reserve\" OR \"US dollar\"",
    },
}

KEYWORDS = {
    "index": {
        "bull": ["rally", "record high", "surge", "beats", "rate cut", "soft landing",
                 "cooling inflation", "gains", "jumps", "optimism", "rebound"],
        "bear": ["selloff", "sell-off", "plunge", "slump", "rate hike", "hot inflation",
                 "recession", "tumble", "tariff", "fears", "falls", "drops", "slides", "hawkish"],
    },
    "gold": {
        "bull": ["safe haven", "safe-haven", "rate cut", "dovish", "weaker dollar",
                 "dollar falls", "geopolitical", "war", "central bank buying",
                 "inflation fears", "record high", "rallies", "surges"],
        "bear": ["rate hike", "hawkish", "stronger dollar", "dollar rises", "yields rise",
                 "yields jump", "strong jobs", "profit-taking", "falls", "slides", "drops"],
    },
}

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(),
              RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3)])
log = logging.getLogger("bot")
HEADERS = {"User-Agent": "Mozilla/5.0 (trade-alert-bot)"}

# ----------------------------- INDICATORS -----------------------------------

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def get_prices(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval,
                     progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df

# ----------------------------- NEWS & CALENDAR -------------------------------

def fetch_news(query, limit=8):
    """Google News RSS, last 24h."""
    url = (f"https://news.google.com/rss/search?q={quote(query)}+when:1d"
           "&hl=en-US&gl=US&ceid=US:en")
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        items = []
        for it in root.iter("item"):
            items.append({
                "title": (it.findtext("title") or "").strip(),
                "link": (it.findtext("link") or "").strip(),
            })
            if len(items) >= limit:
                break
        return items
    except Exception as e:
        log.warning("News fetch failed: %s", e)
        return []


def news_sentiment(items, kind):
    kw = KEYWORDS[kind]
    net = 0
    for it in items:
        t = it["title"].lower()
        net += sum(1 for w in kw["bull"] if w in t)
        net -= sum(1 for w in kw["bear"] if w in t)
    score = 1 if net >= 2 else -1 if net <= -2 else 0
    return net, score


_cal_cache = {"t": 0, "data": []}


def high_impact_events(hours=24):
    """High-impact USD events (CPI, NFP, FOMC...) in the next `hours`."""
    if time.time() - _cal_cache["t"] > 1800:
        try:
            r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                             headers=HEADERS, timeout=15)
            r.raise_for_status()
            _cal_cache["data"] = r.json()
            _cal_cache["t"] = time.time()
        except Exception as e:
            log.warning("Calendar fetch failed: %s", e)
    now = datetime.now(timezone.utc)
    out = []
    for ev in _cal_cache["data"]:
        if ev.get("country") != "USD" or ev.get("impact") != "High":
            continue
        try:
            when = datetime.fromisoformat(ev["date"]).astimezone(timezone.utc)
        except Exception:
            continue
        if now - timedelta(minutes=15) <= when <= now + timedelta(hours=hours):
            out.append({"title": ev.get("title", "?"), "when": when})
    return sorted(out, key=lambda e: e["when"])

# ----------------------------- SESSIONS --------------------------------------

SESSION_DEF = {  # name: (timezone, open, close)
    "LONDON": (ZoneInfo("Europe/London"), dtime(8, 0), dtime(16, 30)),
    "NY": (ZoneInfo("America/New_York"), dtime(9, 30), dtime(16, 0)),
}


def session_info(names, now_utc):
    """Returns (in_session, label, next_open_utc)."""
    for n in names:
        tz, o, c = SESSION_DEF[n]
        loc = now_utc.astimezone(tz)
        if loc.weekday() < 5 and o <= loc.time() <= c:
            return True, n, None
    nxt = []
    for n in names:
        tz, o, _ = SESSION_DEF[n]
        loc = now_utc.astimezone(tz)
        for d in range(0, 8):
            day = loc.date() + timedelta(days=d)
            cand = datetime.combine(day, o, tzinfo=tz)
            if cand.weekday() < 5 and cand > now_utc:
                nxt.append((cand.astimezone(timezone.utc), n))
                break
    t, n = min(nxt)
    return False, n, t

# ----------------------------- ANALYSIS --------------------------------------

def analyze(name, cfg):
    now = datetime.now(timezone.utc)
    h = get_prices(cfg["ticker"], "60d", "1h").iloc[:-1]       # drop forming candle
    d = get_prices(cfg["ticker"], "1y", "1d")

    h["ema20"], h["ema50"], h["ema200"] = ema(h["Close"], 20), ema(h["Close"], 50), ema(h["Close"], 200)
    h["rsi"] = rsi(h["Close"])
    macd = ema(h["Close"], 12) - ema(h["Close"], 26)
    h["hist"] = macd - ema(macd, 9)
    h["atr"] = atr(h)
    d_close, d_ema50 = d["Close"].iloc[-1], ema(d["Close"], 50).iloc[-1]

    last, prev = h.iloc[-1], h.iloc[-2]
    price, a = float(last["Close"]), float(last["atr"])
    reasons_bull, reasons_bear = [], []
    bull = bear = 0

    # 1) Hourly trend (weight 2)
    if last["Close"] > last["ema50"] > last["ema200"]:
        bull += 2; reasons_bull.append("1H uptrend (price > EMA50 > EMA200)")
    elif last["Close"] < last["ema50"] < last["ema200"]:
        bear += 2; reasons_bear.append("1H downtrend (price < EMA50 < EMA200)")

    # 2) Daily bias (weight 1)
    if d_close > d_ema50:
        bull += 1; reasons_bull.append("Daily bias bullish (above daily EMA50)")
    else:
        bear += 1; reasons_bear.append("Daily bias bearish (below daily EMA50)")

    # 3) Pullback to EMA20 (weight 1)
    near20 = abs(price - last["ema20"]) <= 0.5 * a or (
        last["Low"] <= last["ema20"] <= last["High"])
    if near20 and last["Close"] > last["ema50"]:
        bull += 1; reasons_bull.append("Pullback to EMA20 inside an uptrend (better entry price)")
    if near20 and last["Close"] < last["ema50"]:
        bear += 1; reasons_bear.append("Rally into EMA20 inside a downtrend (better entry price)")

    # 4) MACD momentum (weight 1)
    if last["hist"] > 0 and last["hist"] > prev["hist"]:
        bull += 1; reasons_bull.append("MACD momentum rising")
    elif last["hist"] < 0 and last["hist"] < prev["hist"]:
        bear += 1; reasons_bear.append("MACD momentum falling")

    # 5) RSI (weight 1)
    r = float(last["rsi"])
    if 50 < r < 70:
        bull += 1; reasons_bull.append(f"RSI {r:.0f}: bullish momentum, not overbought")
    elif 30 < r < 50:
        bear += 1; reasons_bear.append(f"RSI {r:.0f}: bearish momentum, not oversold")

    # 6) News (weight 1)
    news = fetch_news(cfg["news_q"])
    net, ns = news_sentiment(news, cfg["kind"])
    if ns > 0:
        bull += 1; reasons_bull.append(f"News flow leans positive for {name} (net keyword score {net:+d})")
    elif ns < 0:
        bear += 1; reasons_bear.append(f"News flow leans negative for {name} (net keyword score {net:+d})")

    direction = None
    if bull >= MIN_SCORE and bull > bear:
        direction, score, reasons = "BUY", bull, reasons_bull
    elif bear >= MIN_SCORE and bear > bull:
        direction, score, reasons = "SELL", bear, reasons_bear
    else:
        return {"name": name, "signal": "NO TRADE", "price": price, "bull": bull, "bear": bear, "news": news}

    # ---------- Levels ----------
    sign = 1 if direction == "BUY" else -1
    swing = h["Low"].tail(10).min() if direction == "BUY" else h["High"].tail(10).max()
    dist_swing = abs(price - swing) + 0.25 * a
    sl_dist = min(max(1.5 * a, dist_swing), 3 * a)
    off = cfg["offset"]
    entry = price + off
    sl = price - sign * sl_dist + off
    tp1 = price + sign * 1.5 * sl_dist + off
    tp2 = price + sign * 3.0 * sl_dist + off

    # ---------- Risk rating ----------
    events = high_impact_events(24)
    risk_pts, risk_notes = 0, []
    atr_med = float(h["atr"].tail(100).median())
    if a > 1.5 * atr_med:
        risk_pts += 1; risk_notes.append("volatility is elevated vs normal")
    soon = [e for e in events if e["when"] <= now + timedelta(hours=3)]
    if soon:
        risk_pts += 2; risk_notes.append("high-impact US news within 3 hours")
    if score / 7 < 0.65:
        risk_pts += 1; risk_notes.append("moderate signal strength")
    against_daily = (direction == "BUY" and d_close < d_ema50) or (direction == "SELL" and d_close > d_ema50)
    if against_daily:
        risk_pts += 1; risk_notes.append("trade is against the daily trend")
    if r > 72 and direction == "BUY":
        risk_pts += 1; risk_notes.append("RSI overbought, chasing risk")
    if r < 28 and direction == "SELL":
        risk_pts += 1; risk_notes.append("RSI oversold, chasing risk")
    risk = "LOW" if risk_pts <= 1 else "MEDIUM" if risk_pts == 2 else "HIGH"

    # ---------- Timing ----------
    in_sess, sess, nxt = session_info(cfg["sessions"], now)
    fmt = lambda t: t.astimezone(LOCAL_TZ).strftime("%a %H:%M")
    if soon and (soon[0]["when"] - now) < timedelta(minutes=30):
        timing = (f"WAIT: {soon[0]['title']} at {fmt(soon[0]['when'])}. "
                  "Let the news candle close before entering.")
    elif in_sess:
        timing = (f"{sess} session is open. Enter now or on a small pullback; "
                  f"signal expires {fmt(now + timedelta(hours=2))} (2 candles).")
    else:
        timing = f"Market is quiet. Wait for the {sess} open at {fmt(nxt)} and re-check the setup."

    risk_amt = ACCOUNT_BALANCE * RISK_PCT / 100
    units = risk_amt / sl_dist

    return {
        "name": name, "signal": direction, "price": price, "entry": entry, "sl": sl,
        "tp1": tp1, "tp2": tp2, "sl_dist": sl_dist, "reasons": reasons, "score": score,
        "risk": risk, "risk_notes": risk_notes, "timing": timing, "news": news,
        "events": events, "risk_amt": risk_amt, "units": units,
        "bull": bull, "bear": bear,
    }

# ----------------------------- MESSAGE ---------------------------------------

def build_message(s):
    icon = "🟢" if s["signal"] == "BUY" else "🔴"
    risk_icon = {"LOW": "🟩", "MEDIUM": "🟨", "HIGH": "🟥"}[s["risk"]]
    L = [f"{icon} {s['signal']} {s['name']}",
         f"Signal strength: {s['score']}/7", "",
         "WHY:"]
    L += [f"  - {r}" for r in s["reasons"]]
    L += ["", f"WHEN: {s['timing']}", "",
          "LEVELS:",
          f"  Entry: {s['entry']:.2f}",
          f"  Stop Loss: {s['sl']:.2f}  ({s['sl_dist']:.2f} pts)",
          f"  TP1: {s['tp1']:.2f}  (1.5R, close half, move SL to breakeven)",
          f"  TP2: {s['tp2']:.2f}  (3R, let the rest run)",
          "",
          f"{risk_icon} RISK: {s['risk']}" + (f" ({'; '.join(s['risk_notes'])})" if s["risk_notes"] else ""),
          f"Sizing: risking {RISK_PCT:g}% = ${s['risk_amt']:.2f} -> position of "
          f"{s['units']:.3f} units (oz for gold; $ per point for index CFDs). "
          "Check your broker's contract size."]
    if s["events"]:
        L += ["", "UPCOMING HIGH-IMPACT US EVENTS:"]
        for e in s["events"][:3]:
            L.append(f"  - {e['title']} at {e['when'].astimezone(LOCAL_TZ).strftime('%a %H:%M')}")
    if s["news"]:
        L += ["", "NEWS:"]
        for n in s["news"][:3]:
            L.append(f"  - {n['title']}\n    {n['link']}")
    L += ["", "Not financial advice. Always use your stop loss."]
    return "\n".join(L)


def _send_telegram(text):
    r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                      data={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000],
                            "disable_web_page_preview": True}, timeout=15)
    r.raise_for_status()


def _send_ntfy(text):
    title = "".join(c for c in text.split("\n", 1)[0] if ord(c) < 128).strip() or "Trade Alert"
    r = requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=text[:3900].encode("utf-8"),
                      headers={"Title": title, "Priority": "high"}, timeout=15)
    r.raise_for_status()


def _send_discord(text):
    r = requests.post(DISCORD_WEBHOOK, json={"content": text[:1900]}, timeout=15)
    r.raise_for_status()


def notify(text):
    """Send to every configured channel (Telegram, ntfy, Discord). Prints if none."""
    channels = []
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        channels.append(("Telegram", _send_telegram))
    if NTFY_TOPIC:
        channels.append(("ntfy", _send_ntfy))
    if DISCORD_WEBHOOK:
        channels.append(("Discord", _send_discord))
    delivered = False
    for name, fn in channels:
        try:
            fn(text)
            delivered = True
        except Exception as e:  # never log the exception text: URLs contain secrets
            log.error("%s send failed (%s)", name, type(e).__name__)
    if not delivered:
        print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60)


# ----------------------------- MAIN LOOP -------------------------------------

def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


STOP = False


def _stop(signum, frame):
    global STOP
    STOP = True
    log.info("Shutdown requested")


def run_cycle(state, verbose=False):
    failures = 0
    for name, cfg in ASSETS.items():
        try:
            s = analyze(name, cfg)
        except Exception as e:
            failures += 1
            log.error("%s analysis failed: %s", name, e)
            continue
        log.info("%s: %s (bull %s / bear %s) @ %.2f", name, s["signal"],
                 s["bull"], s["bear"], s["price"])
        if s["signal"] == "NO TRADE":
            if verbose:
                print(f"{name}: no high-quality setup right now "
                      f"(bull {s['bull']} / bear {s['bear']}, need {MIN_SCORE}).")
            continue
        last = state.get(name, {})
        age_h = (time.time() - last.get("t", 0)) / 3600
        if last.get("signal") == s["signal"] and age_h < COOLDOWN_HOURS:
            continue
        notify(build_message(s))
        state[name] = {"signal": s["signal"], "t": time.time()}
        save_state(state)
    return failures


def sleep_interruptible(seconds):
    end = time.time() + seconds
    while not STOP and time.time() < end:
        time.sleep(1)


def maybe_heartbeat(state):
    """One 'I'm alive' message per day, after 07:00 local time."""
    now_local = datetime.now(LOCAL_TZ)
    if state.get("_heartbeat") != now_local.date().isoformat() and now_local.hour >= 7:
        notify("Daily check: the bot is alive and watching NASDAQ 100 and Gold.")
        state["_heartbeat"] = now_local.date().isoformat()
        save_state(state)


def main():
    state = load_state()
    if "--test" in sys.argv:
        notify("Test alert from Trade Alert Bot. Notifications work.")
        return
    if "--once" in sys.argv:
        fails = run_cycle(state, verbose=True)
        if "--heartbeat" in sys.argv:          # used by the free GitHub Actions setup
            if fails == len(ASSETS) and time.time() - state.get("_fail_t", 0) > 6 * 3600:
                notify("WARNING: the bot cannot get market data right now "
                       "(the data source may be blocking or down).")
                state["_fail_t"] = time.time()
                save_state(state)
            maybe_heartbeat(state)
        return
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    notify("Trade Alert Bot started. Watching NASDAQ 100 and Gold.")
    bad_cycles = 0
    while not STOP:
        fails = run_cycle(state)
        bad_cycles = bad_cycles + 1 if fails == len(ASSETS) else 0
        if bad_cycles == 3:
            notify("WARNING: the bot cannot get market data (3 cycles in a row). "
                   "Check the internet connection or data source.")
        maybe_heartbeat(state)
        sleep_interruptible(CHECK_MINUTES * 60)
    log.info("Stopped cleanly")


if __name__ == "__main__":
    main()
