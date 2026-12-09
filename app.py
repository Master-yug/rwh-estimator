"""CV232TA // Hydrological Runoff & Rainwater Harvesting (RWH) Estimator.

Run:  streamlit run app.py
Data: Open-Meteo Historical Weather API (no key). Falls back to an offline
      Bengaluru climatological normal if the API cannot be reached.
"""
import calendar
import math
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="CV232TA // RWH Estimator", layout="wide",
                   initial_sidebar_state="expanded")

INK, SURFACE, GRID, MUTED = "#0A0A0A", "#F5F5F5", "#E5E5E5", "#525252"
TANKER_L = 12_000
RAINY_DAY_MM = 0.1  # a day counts as "rainy" above this depth

CITIES = {
    "Bengaluru (12.97°N, 77.59°E)": (12.97, 77.59),
    "Mumbai (19.08°N, 72.88°E)": (19.08, 72.88),
    "Chennai (13.08°N, 80.27°E)": (13.08, 80.27),
    "New Delhi (28.61°N, 77.21°E)": (28.61, 77.21),
    "Hyderabad (17.39°N, 78.49°E)": (17.39, 78.49),
}
CUSTOM = "Custom Coordinates"
MATERIALS = {
    "Reinforced Concrete / Paved (C = 0.85)": 0.85,
    "Metal / GI Sheet Roof (C = 0.90)": 0.90,
    "Tiled / Brick Terrace (C = 0.75)": 0.75,
    "Green / Vegetated Roof (C = 0.30)": 0.30,
}
# Offline fallback: Bengaluru monthly normals (mm, sums to ~970) and rainy days
FALLBACK_MM = [3, 6, 12, 50, 125, 85, 115, 140, 180, 185, 55, 14]
FALLBACK_DAYS = [1, 1, 2, 5, 10, 9, 11, 12, 13, 12, 6, 2]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter','Helvetica Neue',Helvetica,Arial,sans-serif; color:#0A0A0A; }
.stApp { background:#FFFFFF; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"], [data-testid="stStatusWidget"] { display:none !important; visibility:hidden; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:2.2rem; max-width:1250px; }
section[data-testid="stSidebar"] { background:#F5F5F5; border-right:1px solid #0A0A0A; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p { font-size:.72rem; letter-spacing:.09em; text-transform:uppercase; color:#525252; }
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"], .stNumberInput input {
  border-radius:0 !important; border:1px solid #0A0A0A !important; background:#FFFFFF !important; font-family:'JetBrains Mono','Courier New',monospace; }
.stNumberInput button { border-radius:0 !important; }
div[data-baseweb="checkbox"] span { border-radius:0 !important; }
.stButton button, .stDownloadButton button { border-radius:0; border:1px solid #0A0A0A; background:#FFFFFF; color:#0A0A0A;
  text-transform:uppercase; letter-spacing:.09em; font-size:.72rem; font-weight:600; }
.stButton button:hover, .stDownloadButton button:hover { background:#0A0A0A; color:#FFFFFF; border:1px solid #0A0A0A; }
.hdr { font-family:'JetBrains Mono','Courier New',monospace; font-size:1.35rem; font-weight:700; letter-spacing:.04em; }
.sub { font-size:.78rem; color:#525252; letter-spacing:.06em; text-transform:uppercase; margin:.3rem 0 .6rem 0; }
hr.rule { border:0; border-top:1px solid #0A0A0A; margin:.4rem 0 1.4rem 0; }
.kpi { border:1px solid #0A0A0A; border-radius:0; padding:14px 16px; background:#FFFFFF; }
.kpi-label { font-size:.68rem; letter-spacing:.12em; text-transform:uppercase; color:#525252; }
.kpi-value { font-family:'JetBrains Mono','Courier New',monospace; font-size:2rem; font-weight:700; line-height:1.25; }
.kpi-unit { font-size:.8rem; font-weight:400; color:#525252; margin-left:.4rem; }
.strip { border:1px solid #E5E5E5; background:#F5F5F5; padding:10px 16px; margin-top:12px; font-size:.78rem; color:#525252; letter-spacing:.04em; }
.strip b { font-family:'JetBrains Mono','Courier New',monospace; color:#0A0A0A; font-weight:700; }
.sec { font-family:'JetBrains Mono','Courier New',monospace; font-size:.74rem; letter-spacing:.14em; text-transform:uppercase;
  border-bottom:1px solid #0A0A0A; padding-bottom:6px; margin:2rem 0 1rem 0; }
.note { font-size:.74rem; color:#525252; }
table { border-collapse:collapse; width:100%; font-family:'JetBrains Mono','Courier New',monospace; font-size:.74rem; }
thead th { background:#F5F5F5 !important; color:#0A0A0A !important; border-bottom:1px solid #0A0A0A !important; text-transform:uppercase; letter-spacing:.05em; font-size:.66rem; }
tbody td, thead th { border-left:0 !important; border-right:0 !important; border-top:0 !important; }
tbody td { border-bottom:1px solid #E5E5E5 !important; }
tbody tr:last-child td { border-top:1px solid #0A0A0A !important; font-weight:700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Fetching rainfall from Open-Meteo...")
def load_daily(lat: float, lon: float, year: int):
    """Daily precipitation (mm) for a full calendar year. Returns (df, error)."""
    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={"latitude": lat, "longitude": lon,
                    "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
                    "daily": "precipitation_sum", "timezone": "auto"},
            timeout=10)
        r.raise_for_status()
        d = r.json()["daily"]
        df = pd.DataFrame({"date": pd.to_datetime(d["time"]),
                           "precip": pd.to_numeric(d["precipitation_sum"], errors="coerce")}).fillna(0.0)
        if df.empty:
            raise ValueError("empty response")
        return df, None
    except Exception as exc:  # offline, rate-limited, bad JSON...
        return None, str(exc)


def monthly_rainfall(daily, first_flush_mm):
    """Monthly rain, rainy days and effective rain after first-flush loss."""
    if daily is None:
        rain = np.array(FALLBACK_MM, float)
        days = np.array(FALLBACK_DAYS, float)
        eff = np.maximum(rain - first_flush_mm * days, 0) if first_flush_mm else rain
    else:
        d = daily.copy()
        d["m"] = d["date"].dt.month
        rainy = d["precip"] > RAINY_DAY_MM
        d["eff"] = np.where(rainy, np.maximum(d["precip"] - first_flush_mm, 0), d["precip"])
        d["rainy"] = rainy.astype(int)
        g = d.groupby("m").agg(rain=("precip", "sum"), days=("rainy", "sum"), eff=("eff", "sum"))
        g = g.reindex(range(1, 13), fill_value=0)
        rain, days, eff = g["rain"].to_numpy(), g["days"].to_numpy(), g["eff"].to_numpy()
    return rain, days, eff


def tex(x, d=0):
    return f"{x:,.{d}f}".replace(",", "{,}")


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("**INPUTS**")
    loc = st.selectbox("Location", list(CITIES) + [CUSTOM])
    if loc == CUSTOM:
        lat = st.number_input("Latitude (°)", -90.0, 90.0, 12.97, 0.01, format="%.2f")
        lon = st.number_input("Longitude (°)", -180.0, 180.0, 77.59, 0.01, format="%.2f")
        loc_name = f"{lat:.2f}°, {lon:.2f}°"
    else:
        lat, lon = CITIES[loc]
        loc_name = loc.split(" (")[0]
    area = st.number_input("Catchment area A (m²)", min_value=10.0, value=2500.0, step=50.0)
    mat = st.selectbox("Roof surface material (C)", list(MATERIALS))
    C = MATERIALS[mat]
    pop = st.number_input("Campus population (students + staff)", min_value=1, value=500, step=50)
    per_cap = st.slider("Daily per capita demand (L/person/day)", 10, 150, 45)
    ff_on = st.checkbox("First-flush loss (1.5 mm per rainy day)", value=True)
    if st.button("Retry live data fetch"):
        st.cache_data.clear()
        st.rerun()

FF_MM = 1.5 if ff_on else 0.0
YEAR = date.today().year - 1

# ----------------------------- Data & calculations -----------------------------
daily, err = load_daily(round(lat, 2), round(lon, 2), YEAR)
rain, rdays, eff = monthly_rainfall(daily, FF_MM)
live = daily is not None
source = (f"Open-Meteo archive, calendar year {YEAR}" if live
          else "Offline fallback: Bengaluru climatological normal")

harvest = C * eff * area                      # Q = C x I_eff x A  (1 mm on 1 m2 = 1 L)
days_in_month = [calendar.monthrange(YEAR, m)[1] for m in range(1, 13)]
demand = np.array([pop * per_cap * d for d in days_in_month], float)

ann_rain, ann_eff = rain.sum(), eff.sum()
ann_h, ann_d = harvest.sum(), demand.sum()
coverage = ann_h / ann_d * 100
tankers = int(ann_h // TANKER_L)
sump_kl = math.ceil(harvest.max() / 1000 / 10) * 10  # peak-month capture, next 10 kL
months = [calendar.month_abbr[m] for m in range(1, 13)]

# ----------------------------- Header -----------------------------
st.markdown('<div class="hdr">CV232TA // HYDROLOGICAL RUNOFF &amp; RWH ESTIMATOR</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub">{loc_name} · {area:,.0f} m² · {mat.split(" (")[0]} · {pop:,} persons</div>', unsafe_allow_html=True)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

if not live:
    st.warning(f"Live data unavailable ({err}). Showing Bengaluru normals regardless of the selected location. "
               "Use 'Retry live data fetch' in the sidebar when back online.")

# ----------------------------- KPIs -----------------------------
def kpi(col, label, value, unit):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>'
                 f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div></div>',
                 unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Annual rainfall", f"{ann_rain:,.0f}", "mm")
kpi(c2, "Harvestable volume", f"{ann_h / 1e6:,.2f}", "million L")
kpi(c3, "Demand coverage", f"{coverage:,.1f}", "%")
kpi(c4, "12 kL tankers saved", f"{tankers:,}", "count")
st.markdown(f'<div class="strip">RECOMMENDED SUMP <b>{sump_kl:,} kL</b> &nbsp;|&nbsp; '
            f'PEAK MONTH <b>{months[int(harvest.argmax())]}</b> &nbsp;|&nbsp; SOURCE <b>{source}</b></div>',
            unsafe_allow_html=True)

# ----------------------------- Chart -----------------------------
st.markdown('<div class="sec">01 / Monthly harvestable water vs campus demand</div>', unsafe_allow_html=True)
fig = go.Figure()
fig.add_bar(x=months, y=harvest / 1000, name="Harvestable water", marker_color=INK,
            customdata=harvest, hovertemplate="%{x}<br>Harvest: %{customdata:,.0f} L<extra></extra>")
fig.add_trace(go.Scatter(x=months, y=demand / 1000, name="Campus demand", mode="lines",
                         line=dict(color="#737373", width=2, dash="dash"), customdata=demand,
                         hovertemplate="%{x}<br>Demand: %{customdata:,.0f} L<extra></extra>"))
fig.update_layout(
    height=430, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", bargap=0.35,
    font=dict(family="Inter, Helvetica Neue, Arial", color=INK, size=12),
    margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(showgrid=False, linecolor=INK, ticks="outside"),
    yaxis=dict(title="Volume (kL)", gridcolor=GRID, zeroline=True, zerolinecolor=INK, showline=False, tickformat=","),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=INK, font=dict(family="JetBrains Mono, Courier New", color=INK)))
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ----------------------------- Breakdown + ledger -----------------------------
left, right = st.columns([1, 1.25], gap="large")
with left:
    st.markdown('<div class="sec">02 / Engineering breakdown</div>', unsafe_allow_html=True)
    st.latex(rf"Q = C \times I_{{\mathrm{{eff}}}} \times A")
    st.latex(rf"Q = {C:.2f} \times {tex(ann_eff, 1)}\,\mathrm{{mm}} \times {tex(area)}\,\mathrm{{m^2}} = {tex(ann_h)}\ \mathrm{{L}}")
    st.latex(rf"D = N \times q \times \textstyle\sum d = {tex(pop)} \times {per_cap} \times {sum(days_in_month)} = {tex(ann_d)}\ \mathrm{{L}}")
    st.latex(rf"S = \frac{{Q}}{{D}} \times 100 = \frac{{{tex(ann_h)}}}{{{tex(ann_d)}}} \times 100 = {coverage:,.1f}\,\%")
    st.latex(rf"\left\lfloor \frac{{Q}}{{{tex(TANKER_L)}}} \right\rfloor = {tankers:,}\ \text{{tankers}}")
    ff_txt = (f"First flush: 1.5 mm deducted on each of {int(rdays.sum())} rainy days "
              f"(> {RAINY_DAY_MM} mm), cutting {ann_rain:,.0f} mm to {ann_eff:,.0f} mm effective." if ff_on
              else "First-flush loss disabled: effective rainfall equals measured rainfall.")
    st.markdown(f'<div class="note">{ff_txt}<br>1 mm of rain on 1 m² of roof = 1 L. '
                f'Sump is sized to hold the peak-month capture, rounded up to 10 kL. '
                f'Coverage above 100% means the roof yields more than annual demand, '
                f'but only if storage can carry monsoon surplus into dry months.</div>', unsafe_allow_html=True)

ledger = pd.DataFrame({
    "Month": months, "Rainfall (mm)": rain.round(1), "Rainy days": rdays.astype(int),
    "Effective rain (mm)": eff.round(1), "Harvest (L)": harvest.round(0),
    "Demand (L)": demand.round(0), "Balance (L)": (harvest - demand).round(0)})
total = {"Month": "Total", "Rainfall (mm)": ledger["Rainfall (mm)"].sum(), "Rainy days": ledger["Rainy days"].sum(),
         "Effective rain (mm)": ledger["Effective rain (mm)"].sum(), "Harvest (L)": ledger["Harvest (L)"].sum(),
         "Demand (L)": ledger["Demand (L)"].sum(), "Balance (L)": ledger["Balance (L)"].sum()}
ledger = pd.concat([ledger, pd.DataFrame([total])], ignore_index=True)

with right:
    st.markdown('<div class="sec">03 / Month-by-month hydrological ledger</div>', unsafe_allow_html=True)
    shown = ledger.copy()
    for col in shown.columns[1:]:
        dec = 1 if "mm" in col else 0
        shown[col] = shown[col].map(lambda v, dec=dec: f"{v:,.{dec}f}")
    st.table(shown.set_index("Month"))
    st.download_button("Download ledger (.csv)", ledger.to_csv(index=False).encode("utf-8"),
                       file_name=f"rwh_ledger_{loc_name.replace(' ', '_')}_{YEAR}.csv", mime="text/csv")
