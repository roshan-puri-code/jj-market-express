import joblib
import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="J&J Market Express – Live Wait Check", layout="centered")

@st.cache_resource
def load_artifacts():
    return joblib.load("wait_time_artifacts.joblib")

art = load_artifacts()
con = duckdb.connect(art["db_path"], read_only=True)

st.title("🛒 J&J Market Express – Live Wait Time Checker")
stores = con.execute("SELECT DISTINCT store_id FROM stores ORDER BY store_id").df()["store_id"].tolist()
min_ts, max_ts = con.execute("SELECT MIN(placed_ts), MAX(placed_ts) FROM orders_context").fetchone()

c1, c2, c3 = st.columns(3)
with c1:
    store = st.selectbox("Store", stores)
with c2:
    channel = st.radio("Delivery Mode", ["curbside", "courier"], horizontal=True)
with c3:
    default_dt = pd.Timestamp("2026-10-10 19:00:00")
    if not (min_ts <= default_dt <= max_ts):
        default_dt = pd.Timestamp(max_ts) - pd.Timedelta(hours=2)
    d_in = st.date_input("Date", value=default_dt.date(), min_value=min_ts.date(), max_value=max_ts.date())
    t_in = st.time_input("Time ('Now')", value=default_dt.time())

now_ts = pd.Timestamp.combine(d_in, t_in)
day_start = now_ts.floor("D")

day_orders = con.execute(f"""
    SELECT order_id, placed_ts, ready_ts, cancel_ts, n_items
    FROM orders_context
    WHERE store_id = '{store}'
      AND placed_ts >= TIMESTAMP '{day_start}'
      AND placed_ts <= TIMESTAMP '{now_ts}'
""").df()

grid_start = day_orders["placed_ts"].min().floor("15min") if len(day_orders) > 0 else day_start + pd.Timedelta(hours=8)
grid = pd.date_range(start=min(grid_start, now_ts), end=now_ts, freq="15min")

rows = []
for t in grid:
    p15 = ((day_orders["placed_ts"] >= t - pd.Timedelta(minutes=15)) & (day_orders["placed_ts"] < t)).sum()
    opn = ((day_orders["placed_ts"] <= t) &
           (day_orders["ready_ts"].isna() | (day_orders["ready_ts"] > t)) &
           (day_orders["cancel_ts"].isna() | (day_orders["cancel_ts"] > t))).sum()
    rows.append({"time": t, "new_orders_15m": p15, "active_orders": opn})
df_busy = pd.DataFrame(rows)

cur_open = int(df_busy["active_orders"].iloc[-1]) if len(df_busy) > 0 else 0
cur_items = int(day_orders.loc[
    (day_orders["placed_ts"] <= now_ts) &
    (day_orders["ready_ts"].isna() | (day_orders["ready_ts"] > now_ts)) &
    (day_orders["cancel_ts"].isna() | (day_orders["cancel_ts"] > now_ts)), "n_items"
].sum()) if len(day_orders) > 0 else 0
last_30m = int(((day_orders["placed_ts"] > now_ts - pd.Timedelta(minutes=30)) & (day_orders["placed_ts"] <= now_ts)).sum()) if len(day_orders) > 0 else 0

hr_ts = now_ts.floor("h")
ctx = con.execute(f"SELECT * FROM orders_context WHERE store_id = '{store}' AND placed_hour = TIMESTAMP '{hr_ts}' LIMIT 1").df()

prom_win = 35.0 if channel == "courier" else 45.0
feat = {
    "elapsed_min": 0.0, "time_to_promise_min": prom_win, "pct_promise_elapsed": 0.0,
    "picking_started_now": 0, "time_in_picking_min": 0.0,
    "channel_is_courier": 1 if channel == "courier" else 0,
    "n_items": 15.0, "n_frozen": 2.0, "basket_value": 95.0,
    "hour_of_day": now_ts.hour, "day_of_week": now_ts.dayofweek,
    "store_open_orders_now": cur_open, "store_open_items_now": cur_items,
    "orders_placed_last_30m": last_30m, "store_id": store
}
for c in art["num_context_cols"]:
    feat[c] = float(ctx[c].iloc[0]) if (len(ctx) > 0 and pd.notna(ctx[c].iloc[0])) else np.nan

X_new = pd.get_dummies(pd.DataFrame([feat]), columns=["store_id"], drop_first=True).reindex(columns=art["final_features"], fill_value=0)
low_m = max(10, int(np.floor(art["reg_q15"].predict(X_new)[0])))
mid_m = max(low_m + 2, int(np.round(art["reg_mean"].predict(X_new)[0])))
high_m = max(mid_m + 4, int(np.ceil(art["reg_q85"].predict(X_new)[0])))

st.divider()
m1, m2 = st.columns(2)
m1.metric(f"Predicted Wait ({channel.title()})", f"{low_m} – {high_m} min", f"Standard promise: {int(prom_win)} min")
status_txt = "Quiet" if cur_open <= 5 else ("Moderate" if cur_open <= 12 else "Very Busy")
m2.metric(f"{store} Store Status", f"{status_txt} ({cur_open} active orders)")

fig = go.Figure()
fig.add_trace(go.Bar(x=df_busy["time"], y=df_busy["new_orders_15m"], name="New Orders (per 15 min)", marker_color="#90caf9", opacity=0.6))
fig.add_trace(go.Scatter(x=df_busy["time"], y=df_busy["active_orders"], name="Active Orders in Store", mode="lines", line=dict(color="#1565c0", width=3)))
fig.update_layout(
    title=f"How Busy {store} Is Today (Up to {now_ts.strftime('%I:%M %p')})",
    xaxis_title="Time of Day", yaxis_title="Number of Orders", height=360
)
st.plotly_chart(fig, use_container_width=True)
