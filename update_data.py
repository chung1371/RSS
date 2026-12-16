import json
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARKS = [
    {"symbol": "QQQ", "name": "納斯達克 100 ETF", "short": "QQQ"},
    {"symbol": "^IXIC", "name": "納斯達克綜合指數", "short": "IXIC"},
    {"symbol": "SPY", "name": "標普 500 ETF", "short": "SPY"},
]

PART1_ETFS = [
    {"symbol": "QQQ", "name": "納斯達克 100", "category": "基準錨點", "tier": "bench"},
    {"symbol": "SPY", "name": "標普 500", "category": "大盤指數", "tier": "part1"},
    {"symbol": "DIA", "name": "道瓊斯工業", "category": "大盤指數", "tier": "part1"},
    {"symbol": "IWM", "name": "羅素 2000 小型股", "category": "大盤指數", "tier": "part1"},
    {"symbol": "IBIT", "name": "比特幣現貨", "category": "跨資產", "tier": "part1"},
    {"symbol": "GLD", "name": "黃金現貨", "category": "跨資產", "tier": "part1"},
    {"symbol": "USO", "name": "美國 WTI 原油", "category": "跨資產", "tier": "part1"},
]

PART2_ETFS = [
    # --- 基準參照線 ---
    {"symbol": "QQQ", "name": "納斯達克 100 (基準參照)", "category": "基準錨點", "tier": "bench"},
    # --- 11 大類板塊 (major) ---
    {"symbol": "XLK", "name": "科技大板塊", "category": "科技與AI", "tier": "major"},
    {"symbol": "XLC", "name": "通訊服務大板塊", "category": "消費與防禦", "tier": "major"},
    {"symbol": "XLY", "name": "可選消費大板塊", "category": "消費與防禦", "tier": "major"},
    {"symbol": "XLP", "name": "必需消費大板塊", "category": "消費與防禦", "tier": "major"},
    {"symbol": "XLF", "name": "金融大板塊", "category": "金融", "tier": "major"},
    {"symbol": "XLV", "name": "醫療大板塊", "category": "醫療保健", "tier": "major"},
    {"symbol": "XLI", "name": "工業大板塊", "category": "工業與房建", "tier": "major"},
    {"symbol": "XLE", "name": "能源大板塊", "category": "能源與電力", "tier": "major"},
    {"symbol": "XLB", "name": "原物料大板塊", "category": "原物料與礦業", "tier": "major"},
    {"symbol": "XLU", "name": "公用事業大板塊", "category": "消費與防禦", "tier": "major"},
    {"symbol": "XLRE", "name": "房地產信託 REITs", "category": "工業與房建", "tier": "major"},
    # --- 29 細分行業與主題 (sub) ---
    {"symbol": "SMH", "name": "半導體", "category": "科技與AI", "tier": "sub"},
    {"symbol": "IGV", "name": "軟件 / SaaS", "category": "科技與AI", "tier": "sub"},
    {"symbol": "CIBR", "name": "網絡安全", "category": "科技與AI", "tier": "sub"},
    {"symbol": "FDN", "name": "互聯網與平台", "category": "科技與AI", "tier": "sub"},
    {"symbol": "BOTZ", "name": "AI 與機械人", "category": "科技與AI", "tier": "sub"},
    {"symbol": "WGMI", "name": "加密礦企與算力", "category": "科技與AI", "tier": "sub"},
    {"symbol": "XBI", "name": "生物科技(等權)", "category": "醫療保健", "tier": "sub"},
    {"symbol": "IHI", "name": "醫療器械", "category": "醫療保健", "tier": "sub"},
    {"symbol": "IHF", "name": "醫療保險與服務", "category": "醫療保健", "tier": "sub"},
    {"symbol": "KBE", "name": "銀行業(等權)", "category": "金融", "tier": "sub"},
    {"symbol": "KRE", "name": "地區銀行(等權)", "category": "金融", "tier": "sub"},
    {"symbol": "IAI", "name": "券商與交易所", "category": "金融", "tier": "sub"},
    {"symbol": "KIE", "name": "保險業(等權)", "category": "金融", "tier": "sub"},
    {"symbol": "XAR", "name": "航太與軍工(等權)", "category": "工業與房建", "tier": "sub"},
    {"symbol": "PAVE", "name": "美國基礎建設", "category": "工業與房建", "tier": "sub"},
    {"symbol": "IYT", "name": "交通物流", "category": "工業與房建", "tier": "sub"},
    {"symbol": "JETS", "name": "航空業", "category": "工業與房建", "tier": "sub"},
    {"symbol": "XHB", "name": "房屋建築(等權)", "category": "工業與房建", "tier": "sub"},
    {"symbol": "XOP", "name": "油氣開採(等權)", "category": "能源與電力", "tier": "sub"},
    {"symbol": "OIH", "name": "石油服務與設備", "category": "能源與電力", "tier": "sub"},
    {"symbol": "URA", "name": "核能與鈾礦", "category": "能源與電力", "tier": "sub"},
    {"symbol": "GRID", "name": "智能電網", "category": "能源與電力", "tier": "sub"},
    {"symbol": "TAN", "name": "太陽能與潔淨能源", "category": "能源與電力", "tier": "sub"},
    {"symbol": "XME", "name": "金屬與礦業(等權)", "category": "原物料與礦業", "tier": "sub"},
    {"symbol": "COPX", "name": "銅礦", "category": "原物料與礦業", "tier": "sub"},
    {"symbol": "GDX", "name": "黃金開採", "category": "原物料與礦業", "tier": "sub"},
    {"symbol": "SIL", "name": "白銀開採", "category": "原物料與礦業", "tier": "sub"},
    {"symbol": "XRT", "name": "零售業(等權)", "category": "消費與防禦", "tier": "sub"},
    {"symbol": "PEJ", "name": "餐飲與休閒娛樂", "category": "消費與防禦", "tier": "sub"},
]

PERIODS = {
    "4d": 4,
    "9d": 9,
    "18d": 18,
    "45d": 45,
    "90d": 90,
    "180d": 180,
}


def safe_round(val, digits=2):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    return round(float(val), digits)


def calc_metrics(series: pd.Series):
    s = series.dropna()
    if len(s) < 2:
        return None

    price = float(s.iloc[-1])
    returns = {}
    for key, lookback in PERIODS.items():
        if len(s) > lookback and s.iloc[-(lookback + 1)] != 0:
            prev = float(s.iloc[-(lookback + 1)])
            returns[key] = safe_round((price / prev - 1.0) * 100.0, 2)
        else:
            returns[key] = None

    ema10 = float(s.ewm(span=10, adjust=False).mean().iloc[-1]) if len(s) >= 10 else None
    ema20 = float(s.ewm(span=20, adjust=False).mean().iloc[-1]) if len(s) >= 20 else None
    sma50 = float(s.rolling(window=50).mean().iloc[-1]) if len(s) >= 50 else None

    dist_ema10 = safe_round((price / ema10 - 1.0) * 100.0, 2) if ema10 else None
    dist_ema20 = safe_round((price / ema20 - 1.0) * 100.0, 2) if ema20 else None
    dist_sma50 = safe_round((price / sma50 - 1.0) * 100.0, 2) if sma50 else None

    if ema10 is not None and ema20 is not None:
        if price >= ema10 and ema10 >= ema20:
            trend = "bull"
        elif price >= ema20:
            trend = "pullback"
        elif sma50 is not None and price >= sma50:
            trend = "neutral"
        else:
            trend = "bear"
    else:
        trend = "neutral"

    return {
        "price": safe_round(price, 2),
        "returns": returns,
        "ema10_dist": dist_ema10,
        "ema20_dist": dist_ema20,
        "sma50_dist": dist_sma50,
        "above_ema10": bool(ema10 is not None and price >= ema10),
        "above_ema20": bool(ema20 is not None and price >= ema20),
        "trend": trend,
    }


def main():
    all_symbols = sorted(
        list(
            {item["symbol"] for item in BENCHMARKS}
            | {item["symbol"] for item in PART1_ETFS}
            | {item["symbol"] for item in PART2_ETFS}
        )
    )

    print(f"Fetching {len(all_symbols)} symbols (2y daily) from Yahoo Finance...")
    raw = yf.download(
        tickers=all_symbols,
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty data.")

    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
    else:
        close_df = raw[["Close"]].copy()

    close_df = close_df.dropna(how="all")
    if "QQQ" not in close_df.columns or close_df["QQQ"].dropna().empty:
        raise RuntimeError("Benchmark QQQ data missing.")

    # 以 QQQ 有效交易日作為主時間軸，確保所有 ETF 嚴格對齊
    master_index = close_df["QQQ"].dropna().index
    aligned_df = close_df.reindex(master_index).ffill(limit=2)
    market_date = master_index[-1].strftime("%Y-%m-%d")

    benchmarks_out = {}
    for b in BENCHMARKS:
        sym = b["symbol"]
        if sym in aligned_df.columns:
            m = calc_metrics(aligned_df[sym])
            if m:
                benchmarks_out[sym] = {
                    "symbol": sym,
                    "name": b["name"],
                    "short": b["short"],
                    **m,
                }

    def build_section(etf_list):
        rows = []
        for item in etf_list:
            sym = item["symbol"]
            if sym not in aligned_df.columns:
                print(f"Warning: {sym} not found in download.")
                continue
            m = calc_metrics(aligned_df[sym])
            if not m:
                print(f"Warning: insufficient data for {sym}.")
                continue
            rows.append({**item, **m})
        return rows

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    output = {
        "market_date": market_date,
        "updated_hkt": hkt_now,
        "default_benchmark": "QQQ",
        "periods": list(PERIODS.keys()),
        "benchmarks": benchmarks_out,
        "part1": build_section(PART1_ETFS),
        "part2": build_section(PART2_ETFS),
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(
        f"Done! Market date: {market_date} | "
        f"Part 1: {len(output['part1'])} | Part 2: {len(output['part2'])}"
    )


if __name__ == "__main__":
    main()
