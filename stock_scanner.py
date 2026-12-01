
    
 import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go

st.set_page_config(page_title="Stock Scanner", page_icon="📈", layout="wide")

st.title("📈 Stock Scanner")
st.caption("Scan with Anchored VWAPs, Volume & Order Flow proxies • Includes Backtest")

UNIVERSES = {
    "Mag 7 + Popular": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AMD", "NFLX", "CRM", "ADBE", "ORCL", "INTC", "QCOM", "AVGO"],
    "High Volume Tech": ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META", "GOOGL", "AMZN", "PLTR", "SOFI", "COIN", "MSTR", "SMCI", "ARM", "AVGO"],
    "Blue Chips": ["AAPL", "MSFT", "JPM", "JNJ", "V", "PG", "UNH", "HD", "DIS", "BA", "CAT", "GE", "IBM", "KO", "PEP"],
    "Custom": []
}

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_anchored_vwap(df, anchor_idx):
    if anchor_idx is None or anchor_idx >= len(df) or anchor_idx < 0:
        return np.nan, None
    subset = df.iloc[anchor_idx:]
    if subset.empty or subset['Volume'].sum() == 0:
        return np.nan, None
    typical_price = (subset['High'] + subset['Low'] + subset['Close']) / 3
    cum_pv = (typical_price * subset['Volume']).cumsum()
    cum_vol = subset['Volume'].cumsum()
    avwap = cum_pv / cum_vol
    return float(avwap.iloc[-1]), avwap

def find_anchor(df, method, lookback=30):
    if len(df) < lookback:
        lookback = len(df)
    recent = df.iloc[-lookback:]
    if method == "Recent Low":
        idx = recent['Low'].idxmin()
        return df.index.get_loc(idx)
    elif method == "Recent High":
        idx = recent['High'].idxmax()
        return df.index.get_loc(idx)
    elif method == "N Days Ago":
        return max(0, len(df) - lookback)
    elif method == "Session Start (approx)":
        return max(0, len(df) - 1)
    else:
        return max(0, len(df) - 20)

def estimate_order_flow(df, lookback=20):
    up_vol = np.where(df['Close'] > df['Open'], df['Volume'], 0)
    down_vol = np.where(df['Close'] < df['Open'], df['Volume'], 0)
    neutral_mask = df['Close'] == df['Open']
    up_vol = np.where(neutral_mask & (df['Close'] > df['Close'].shift(1)), df['Volume'], up_vol)
    down_vol = np.where(neutral_mask & (df['Close'] < df['Close'].shift(1)), df['Volume'], down_vol)
    
    recent_up = up_vol[-lookback:].sum() if len(up_vol) >= lookback else up_vol.sum()
    recent_down = down_vol[-lookback:].sum() if len(down_vol) >= lookback else down_vol.sum()
    total_recent = recent_up + recent_down
    buy_pressure = recent_up / total_recent if total_recent > 0 else 0.5
    est_delta = recent_up - recent_down
    vol_climax = df['Volume'].iloc[-1] / df['Volume'].iloc[-min(lookback, len(df)):].max() if len(df) > 0 else 0
    
    return {
        "buy_pressure": buy_pressure,
        "est_delta": est_delta,
        "vol_climax": vol_climax,
    }

@st.cache_data(ttl=300)
def fetch_data(tickers, period="1y"):
    if not tickers:
        return pd.DataFrame()
    data = yf.download(tickers, period=period, group_by='ticker', auto_adjust=True, threads=True, progress=False)
    return data

def scan_stocks(tickers, filters, anchor_methods, anchor_lookback):
    if not tickers:
        return pd.DataFrame()
    
    with st.spinner(f"Scanning {len(tickers)} stocks..."):
        data = fetch_data(tickers, period="6mo")
    
    results = []
    for ticker in tickers:
        try:
            if len(tickers) == 1:
                df = data.copy()
            else:
                df = data[ticker].copy()
            
            if df.empty or len(df) < 50:
                continue
            
            close = df['Close']
            volume = df['Volume']
            
            current_price = close.iloc[-1]
            prev_close = close.iloc[-2] if len(close) > 1 else current_price
            pct_change = ((current_price - prev_close) / prev_close) * 100
            
            sma20 = close.rolling(20).mean().iloc[-1]
            sma50 = close.rolling(50).mean().iloc[-1]
            avg_volume = volume.rolling(20).mean().iloc[-1]
            current_volume = volume.iloc[-1]
            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
            
            rsi = calculate_rsi(close).iloc[-1]
            
            avwaps = {}
            for method in anchor_methods:
                idx = find_anchor(df, method, anchor_lookback)
                val, _ = calculate_anchored_vwap(df, idx)
                avwaps[method] = val if not pd.isna(val) else current_price
            
            primary_method = anchor_methods[0] if anchor_methods else "N Days Ago"
            primary_avwap = avwaps.get(primary_method, current_price)
            dist_pct = ((current_price - primary_avwap) / primary_avwap) * 100 if primary_avwap else 0
            
            of = estimate_order_flow(df)
            buy_pressure = of["buy_pressure"]
            
            if current_price > primary_avwap and buy_pressure > 0.55:
                signal = "🟢 BUY"
            elif current_price < primary_avwap and buy_pressure < 0.45:
                signal = "🔴 SELL"
            else:
                signal = "⚪ NEUTRAL"
            
            if filters['min_price'] and current_price < filters['min_price']: continue
            if filters['max_price'] and current_price > filters['max_price']: continue
            if filters['min_volume'] and current_volume < filters['min_volume']: continue
            if filters['above_sma20'] and current_price < sma20: continue
            if filters['above_sma50'] and current_price < sma50: continue
            if filters['min_pct_change'] and pct_change < filters['min_pct_change']: continue
            if filters['min_volume_ratio'] and volume_ratio < filters['min_volume_ratio']: continue
            if filters['rsi_min'] and rsi < filters['rsi_min']: continue
            if filters['rsi_max'] and rsi > filters['rsi_max']: continue
            if filters.get('above_avwap') and current_price < primary_avwap: continue
            if filters.get('below_avwap') and current_price > primary_avwap: continue
            if filters.get('min_buy_pressure') and buy_pressure < filters['min_buy_pressure']: continue
            
            row = {
                "Ticker": ticker,
                "Price": round(current_price, 2),
                "Change %": round(pct_change, 2),
                "Volume": int(current_volume),
                "Vol Ratio": round(volume_ratio, 2),
                "Vol Climax": round(of["vol_climax"], 2),
                "Buy Press %": round(buy_pressure * 100, 1),
                "Est Delta": int(of["est_delta"]),
                "SMA20": round(sma20, 2),
                "SMA50": round(sma50, 2),
                "RSI": round(rsi, 1),
                "AVWAP": round(primary_avwap, 2),
                "Dist %": round(dist_pct, 2),
                "Signal": signal,
            }
            for method, val in avwaps.items():
                row[f"AVWAP {method[:8]}"] = round(val, 2)
            results.append(row)
        except Exception:
            continue
    
    if results:
        return pd.DataFrame(results).sort_values("Vol Ratio", ascending=False)
    return pd.DataFrame()

def run_backtest(ticker, hold_days=5, lookback_period="1y", anchor_methods=None, anchor_lookback=30,
                 slippage_pct=0.1, commission_pct=0.05):
    if anchor_methods is None:
        anchor_methods = ["Recent Low"]
    
    hist = yf.Ticker(ticker).history(period=lookback_period)
    if hist.empty or len(hist) < 60:
        return None, None
    
    trades = []
    in_position = False
    entry_price = 0
    entry_idx = 0
    entry_date = None
    
    slip = slippage_pct / 100.0
    comm = commission_pct / 100.0
    
    for i in range(50, len(hist) - 1):
        df_slice = hist.iloc[:i+1]
        close = df_slice['Close']
        current_price = close.iloc[-1]
        
        primary_method = anchor_methods[0]
        idx = find_anchor(df_slice, primary_method, anchor_lookback)
        avwap_val, _ = calculate_anchored_vwap(df_slice, idx)
        if pd.isna(avwap_val):
            avwap_val = current_price
        
        of = estimate_order_flow(df_slice)
        buy_pressure = of["buy_pressure"]
        
        is_buy = current_price > avwap_val and buy_pressure > 0.55
        is_sell = current_price < avwap_val and buy_pressure < 0.45
        
        if not in_position and is_buy:
            in_position = True
            entry_price = current_price * (1 + slip)
            entry_idx = i
            entry_date = hist.index[i]
        elif in_position:
            days_held = i - entry_idx
            exit_now = days_held >= hold_days or is_sell
            if exit_now:
                exit_price = current_price * (1 - slip)
                gross_ret = (exit_price - entry_price) / entry_price
                net_ret = gross_ret - 2 * comm
                ret_pct = net_ret * 100
                trades.append({
                    "Entry Date": entry_date.strftime("%Y-%m-%d"),
                    "Exit Date": hist.index[i].strftime("%Y-%m-%d"),
                    "Entry": round(entry_price, 2),
                    "Exit": round(exit_price, 2),
                    "Return %": round(ret_pct, 2),
                    "Days": days_held,
                    "Win": ret_pct > 0
                })
                in_position = False
    
    if not trades:
        return pd.DataFrame(), {"trades": 0, "win_rate": 0, "avg_return": 0, "slippage": slippage_pct, "commission": commission_pct}
    
    trades_df = pd.DataFrame(trades)
    wins = trades_df["Win"].sum()
    total = len(trades_df)
    win_rate = (wins / total * 100) if total > 0 else 0
    avg_return = trades_df["Return %"].mean()
    
    summary = {
        "trades": total,
        "wins": int(wins),
        "win_rate": round(win_rate, 1),
        "avg_return": round(avg_return, 2),
        "best": round(trades_df["Return %"].max(), 2),
        "worst": round(trades_df["Return %"].min(), 2),
        "slippage": slippage_pct,
        "commission": commission_pct,
    }
    return trades_df, summary

# Sidebar
st.sidebar.header("Scanner Settings")

universe = st.sidebar.selectbox("Universe", list(UNIVERSES.keys()))

if universe == "Custom":
    custom_tickers = st.sidebar.text_area("Enter tickers (comma or space separated)", "AAPL MSFT NVDA")
    tickers = [t.strip().upper() for t in custom_tickers.replace(",", " ").split() if t.strip()]
else:
    tickers = UNIVERSES[universe]
    st.sidebar.info(f"Scanning {len(tickers)} stocks: {', '.join(tickers[:8])}{'...' if len(tickers)>8 else ''}")

st.sidebar.subheader("Anchored VWAPs (multiple)")
anchor_methods = st.sidebar.multiselect(
    "Anchor From",
    ["Recent Low", "Recent High", "N Days Ago", "Session Start (approx)"],
    default=["Recent Low", "N Days Ago"]
)
anchor_lookback = st.sidebar.slider("Lookback / N Days", 10, 120, 30)

st.sidebar.subheader("Filters")
min_price = st.sidebar.number_input("Min Price ($)", value=5.0, min_value=0.0)
max_price = st.sidebar.number_input("Max Price ($)", value=1000.0, min_value=0.0)
min_volume = st.sidebar.number_input("Min Volume", value=1000000, step=100000)
above_sma20 = st.sidebar.checkbox("Price > SMA 20", value=False)
above_sma50 = st.sidebar.checkbox("Price > SMA 50", value=True)
above_avwap = st.sidebar.checkbox("Price > Primary AVWAP (BUY)", value=False)
below_avwap = st.sidebar.checkbox("Price < Primary AVWAP (SELL)", value=False)
min_pct_change = st.sidebar.slider("Min Daily Change %", -10.0, 20.0, -10.0)
min_volume_ratio = st.sidebar.slider("Min Volume Ratio (vs 20d avg)", 0.5, 5.0, 1.0)
min_buy_pressure = st.sidebar.slider("Min Buy Pressure %", 0, 100, 0) / 100.0
rsi_min = st.sidebar.slider("RSI Min", 0, 100, 0)
rsi_max = st.sidebar.slider("RSI Max", 0, 100, 100)

filters = {
    "min_price": min_price,
    "max_price": max_price,
    "min_volume": min_volume,
    "above_sma20": above_sma20,
    "above_sma50": above_sma50,
    "above_avwap": above_avwap,
    "below_avwap": below_avwap,
    "min_pct_change": min_pct_change,
    "min_volume_ratio": min_volume_ratio,
    "min_buy_pressure": min_buy_pressure,
    "rsi_min": rsi_min,
    "rsi_max": rsi_max,
}

if st.sidebar.button("🚀 Run Scan", type="primary") or 'results' not in st.session_state:
    results = scan_stocks(tickers, filters, anchor_methods, anchor_lookback)
    st.session_state.results = results
else:
    results = st.session_state.get('results', pd.DataFrame())

# Display scan results
if not results.empty:
    st.success(f"Found {len(results)} matching stocks")
    
    display_df = results.copy()
    display_df["Price"] = display_df["Price"].apply(lambda x: f"${x:,.2f}")
    display_df["Change %"] = display_df["Change %"].apply(lambda x: f"{x:+.2f}%")
    display_df["Volume"] = display_df["Volume"].apply(lambda x: f"{x:,}")
    if "AVWAP" in display_df.columns:
        display_df["AVWAP"] = display_df["AVWAP"].apply(lambda x: f"${x:,.2f}")
    display_df["Dist %"] = display_df["Dist %"].apply(lambda x: f"{x:+.2f}%")
    display_df["Buy Press %"] = display_df["Buy Press %"].apply(lambda x: f"{x:.1f}%")
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.subheader("Chart with Multiple Anchored VWAPs")
    selected = st.selectbox("Select stock to chart", results["Ticker"].tolist())
    if selected:
        hist = yf.Ticker(selected).history(period="6mo")
        if not hist.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=hist.index, open=hist['Open'], high=hist['High'],
                low=hist['Low'], close=hist['Close'], name=selected
            ))
            colors = ["cyan", "orange", "lime", "magenta", "yellow"]
            for i, method in enumerate(anchor_methods):
                idx = find_anchor(hist, method, anchor_lookback)
                _, series = calculate_anchored_vwap(hist, idx)
                if series is not None and not series.empty:
                    fig.add_trace(go.Scatter(
                        x=series.index, y=series, mode='lines',
                        name=f"AVWAP {method}",
                        line=dict(color=colors[i % len(colors)], width=2)
                    ))

            # BUY/SELL text labels on chart
            if anchor_methods:
                primary_method = anchor_methods[0]
                buy_x, buy_y, sell_x, sell_y = [], [], [], []
                for j in range(50, len(hist)):
                    df_slice = hist.iloc[:j+1]
                    price = df_slice['Close'].iloc[-1]
                    aidx = find_anchor(df_slice, primary_method, anchor_lookback)
                    aval, _ = calculate_anchored_vwap(df_slice, aidx)
                    if pd.isna(aval):
                        aval = price
                    of = estimate_order_flow(df_slice)
                    bp = of["buy_pressure"]
                    if price > aval and bp > 0.55:
                        buy_x.append(hist.index[j])
                        buy_y.append(hist['Low'].iloc[j] * 0.995)
                    elif price < aval and bp < 0.45:
                        sell_x.append(hist.index[j])
                        sell_y.append(hist['High'].iloc[j] * 1.005)
                if buy_x:
                    fig.add_trace(go.Scatter(
                        x=buy_x, y=buy_y, mode='markers+text',
                        name='BUY',
                        marker=dict(symbol='triangle-up', size=12, color='lime'),
                        text=['BUY'] * len(buy_x),
                        textposition='top center',
                        textfont=dict(color='lime', size=10)
                    ))
                if sell_x:
                    fig.add_trace(go.Scatter(
                        x=sell_x, y=sell_y, mode='markers+text',
                        name='SELL',
                        marker=dict(symbol='triangle-down', size=12, color='red'),
                        text=['SELL'] * len(sell_x),
                        textposition='bottom center',
                        textfont=dict(color='red', size=10)
                    ))

            fig.update_layout(
                title=f"{selected} - Multiple Anchored VWAPs + Signals",
                height=550, template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)
else:
    if tickers:
        st.info("No stocks matched the current filters. Try relaxing the criteria.")
    else:
        st.warning("Please select a universe or enter custom tickers.")

# Backtest section
st.markdown("---")
st.header("Backtest Module")
st.caption("Simulates historical BUY signals (price > primary AVWAP + buy pressure > 55%). Exit after N days or on SELL signal. Win = positive return.")

bt_ticker = st.text_input("Ticker to backtest", value="AAPL")
col1, col2, col3 = st.columns(3)
with col1:
    hold_days = st.number_input("Hold days (max)", min_value=1, max_value=30, value=5)
with col2:
    bt_period = st.selectbox("History period", ["6mo", "1y", "2y"], index=1)
with col3:
    slippage_pct = st.number_input("Slippage % (each side)", min_value=0.0, max_value=2.0, value=0.10, step=0.05)
commission_pct = st.number_input("Commission % (per side)", min_value=0.0, max_value=1.0, value=0.05, step=0.01)

if st.button("Run Backtest"):
    with st.spinner("Running backtest..."):
        trades_df, summary = run_backtest(
            bt_ticker.upper().strip(),
            hold_days=hold_days,
            lookback_period=bt_period,
            anchor_methods=anchor_methods if anchor_methods else ["Recent Low"],
            anchor_lookback=anchor_lookback,
            slippage_pct=slippage_pct,
            commission_pct=commission_pct,
        )
    
    if summary and summary["trades"] > 0:
        st.success(f"**Win Rate: {summary['win_rate']}%** ({summary['wins']}/{summary['trades']} trades)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trades", summary["trades"])
        c2.metric("Win Rate", f"{summary['win_rate']}%")
        c3.metric("Avg Return (net)", f"{summary['avg_return']}%")
        c4.metric("Best / Worst", f"{summary['best']}% / {summary['worst']}%")
        st.caption(f"Includes {summary['slippage']}% slippage per side and {summary['commission']}% commission per side (round-trip {2*summary['commission']:.2f}%).")
        
        st.subheader("Trade History")
        st.dataframe(trades_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No trades generated in the period. Try a longer history or different settings.")

st.sidebar.markdown("---")
st.sidebar.caption("Order flow metrics are volume-direction proxies. Backtest is simplified. Not financial advice.
