"""
Smart Tree Management — Wind Risk Dashboard (Now + 6-day forecast)
--------------------------------------------------------------------
Static tree data (company platform) + live/forecast wind (Open-Meteo, free).
Dark control-room layout: map on the left, tree detail panel on the right,
lead-time slider along the bottom.

Run with:  streamlit run app.py
"""

import io
import json
import os
import time
from datetime import datetime, timedelta, timezone

import altair as alt
import folium
import matplotlib

matplotlib.use("Agg")  # no GUI needed, charts are rendered to memory
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from fpdf import FPDF
from pyproj import Transformer
import streamlit.components.v1 as components
import shapely
from shapely.geometry import MultiPoint, mapping, shape
from streamlit_autorefresh import st_autorefresh
from streamlit_folium import st_folium

# ===========================================================
# CONFIG
# ===========================================================
FILE_PATH = "Putrajaya_Tree.csv"
GRID_PRECISION = 2             # ~1.1 km grid cells
YELLOW_THRESHOLD_RATIO = 0.8   # 80-99% of critical speed = AT RISK
FORECAST_DAYS_AHEAD = 6        # Now + 6 days
MAX_MARKERS_ON_MAP = 4000
REFRESH_MINUTES = 15           # Open-Meteo updates current conditions about every 15 min
BOUNDARY_FILE = "precinct_boundaries.geojson"  # optional official boundaries (WGS84 lon/lat)
# Border colours avoid red / yellow / green so they never get confused with tree status dots
PRECINCT_COLORS = ["#00e5ff", "#ff4fd8", "#b794ff", "#ffffff", "#4da3ff", "#ff8fab"]

STATUS_COLORS = {"SAFE": "#1fb85a", "AT RISK": "#f2c200", "DANGER": "#e5393a"}
STATUS_PRIORITY = {"DANGER": 0, "AT RISK": 1, "SAFE": 2}
ACCENT = "#22b8e0"

# Streamlit Cloud servers run on UTC, so always use Malaysia time (UTC+8, no daylight saving)
MY_TZ = timezone(timedelta(hours=8))


def now_my() -> datetime:
    return datetime.now(MY_TZ)

st.set_page_config(page_title="Putrajaya Tree Wind Risk", layout="wide", page_icon="🌳")
st_autorefresh(interval=REFRESH_MINUTES * 60 * 1000, key="auto_refresh")

# ===========================================================
# DARK PROFESSIONAL THEME
# ===========================================================
st.markdown(
    f"""
    <style>
    .stApp {{ background: #0b1220; }}
    section[data-testid="stSidebar"] {{ background: #0d1526; border-right: 1px solid #1f2d45; }}
    .block-container {{ padding-top: 4rem; padding-bottom: 1rem; max-width: 100%; }}
    h1, h2, h3, h4 {{ color: #e8f0fb !important; font-family: "Segoe UI", sans-serif; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: #111a2b; border: 1px solid #1f2d45; border-radius: 10px;
    }}
    div[data-testid="stMetric"] {{
        background: #111a2b; border: 1px solid #1f2d45; border-radius: 10px; padding: 8px 12px;
    }}
    div[data-testid="stMetricLabel"] p {{ color: #8fa3bf !important; font-size: 0.78rem; }}
    div[data-testid="stMetricValue"] {{ color: #e8f0fb; }}
    .stButton > button, .stDownloadButton > button {{
        background: #111a2b; color: #dbe5f3; border: 1px solid #2a3d5e; border-radius: 8px;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: {ACCENT}; color: {ACCENT};
    }}
    div[data-testid="stVerticalBlock"] {{ gap: 0.6rem; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }}
    .kpi {{ background: #111a2b; border: 1px solid #1f2d45; border-radius: 8px; padding: 7px 12px; min-width: 0; }}
    .kpi-l {{ font-size: 0.68rem; letter-spacing: 0.06em; color: #8fa3bf; text-transform: uppercase; white-space: nowrap; }}
    .kpi-v {{ font-size: 1.45rem; font-weight: 700; color: #e8f0fb; line-height: 1.25; white-space: nowrap; }}
    .kpi-v small {{ font-size: 0.75rem; font-weight: 500; color: #8fa3bf; }}
    .kpi-s {{ font-size: 0.7rem; color: #8fa3bf; white-space: nowrap; }}
    .lead-axis {{ position: relative; height: 40px; margin: 0 10px; }}
    .lead-tick {{ position: absolute; top: 0; transform: translateX(-50%); text-align: center;
        font-size: 0.72rem; line-height: 1.2; color: #8fa3bf; white-space: nowrap; }}
    .lead-tick .tk {{ display: block; width: 1px; height: 7px; background: #3a5078; margin: 0 auto 2px auto; }}
    .lead-tick.sel {{ color: #22b8e0; font-weight: 700; }}
    .lead-tick.sel .tk {{ background: #22b8e0; width: 2px; height: 9px; }}
    [data-testid="stSliderTickBar"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
    [data-testid="stTickBar"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {{ display: none; }}
    .hdr-title {{ font-size: 1.25rem; font-weight: 700; color: #e8f0fb; margin: 0; }}
    .hdr-sub {{ font-family: "Consolas", monospace; font-size: 0.8rem; color: #8fa3bf; margin: 2px 0 0 0; }}
    .lbl {{ font-size: 0.7rem; letter-spacing: 0.08em; color: #8fa3bf; text-transform: uppercase; margin-bottom: 4px; }}
    .stat-big {{ font-size: 1.5rem; font-weight: 700; color: #e8f0fb; line-height: 1.1; }}
    .stat-sub {{ font-size: 0.72rem; color: #8fa3bf; }}
    .badge {{ display:inline-block; padding: 2px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 700; color:#0b1220; }}
    .warn-box {{ border: 1px solid #d98a1c; border-radius: 8px; padding: 10px 12px; background: #1a1409; color: #f3dfb8; }}
    .ok-box {{ border: 1px solid #1f6b43; border-radius: 8px; padding: 10px 12px; background: #0c1a14; color: #b8f3d1; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ===========================================================
# STEP 1 — Static data: load, clean, transform coordinates, grid-assign
# ===========================================================
@st.cache_data
def load_static_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["x", "y", "Critical Wind Speed [kmh]"]).copy()
    df["Critical Wind Speed [kmh]"] = pd.to_numeric(
        df["Critical Wind Speed [kmh]"], errors="coerce"
    )
    df = df.dropna(subset=["Critical Wind Speed [kmh]"]).copy()

    transformer = Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(df["x"].values, df["y"].values)
    df["Latitude"] = lat
    df["Longitude"] = lon
    df["grid_lat"] = df["Latitude"].round(GRID_PRECISION)
    df["grid_lon"] = df["Longitude"].round(GRID_PRECISION)
    return df


try:
    base_df = load_static_data(FILE_PATH)
except FileNotFoundError:
    st.error(f"Couldn't find '{FILE_PATH}'. Put it next to app.py.")
    st.stop()

# ===========================================================
# PRECINCT BORDERS
#   1) If precinct_boundaries.geojson exists next to app.py, those official polygons are used.
#   2) Otherwise an APPROXIMATE outline is drawn around each precinct's trees.
# ===========================================================
@st.cache_data
def load_precinct_borders(pts: pd.DataFrame, file_mtime: float) -> list[dict]:
    out = []
    if os.path.exists(BOUNDARY_FILE):
        with open(BOUNDARY_FILE, encoding="utf-8") as f:
            gj = json.load(f)
        name_keys = ("Precint", "PRECINT", "Precinct", "Presint", "PRESINT", "name", "NAME", "Name")
        for feat in gj.get("features", []):
            props = feat.get("properties") or {}
            name = next((str(props[k]) for k in name_keys if props.get(k) not in (None, "")), "Precinct")
            geom = shape(feat["geometry"])
            if geom.is_empty:
                continue
            rp = geom.representative_point()
            out.append({"name": name, "geometry": mapping(geom), "lat": rp.y, "lon": rp.x})
        if out:
            return out

    concave = getattr(shapely, "concave_hull", None)  # shapely >= 2.0
    for name, g in pts.dropna(subset=["Precint"]).groupby("Precint"):
        if len(g) < 3:
            continue
        # ignore stray mis-located trees (outer 1% on each side) so one outlier can't stretch the outline
        lat_lo, lat_hi = g["Latitude"].quantile([0.01, 0.99])
        lon_lo, lon_hi = g["Longitude"].quantile([0.01, 0.99])
        g = g[g["Latitude"].between(lat_lo, lat_hi) & g["Longitude"].between(lon_lo, lon_hi)]
        if len(g) < 3:
            continue
        mp = MultiPoint(list(zip(g["Longitude"], g["Latitude"])))
        hull = concave(mp, ratio=0.3) if concave else mp.convex_hull
        hull = hull.buffer(0.0004)  # ~40 m so the line sits just outside the outermost trees
        if hull.is_empty:
            continue
        rp = hull.representative_point()
        out.append({"name": str(name), "geometry": mapping(hull), "lat": rp.y, "lon": rp.x})
    return out


# ===========================================================
# STEP 2 — Live + 6-day forecast per grid zone (one API call each, cached 1h)
#    daily index 0 = today, 1..6 = next six days
# ===========================================================
@st.cache_data(ttl=REFRESH_MINUTES * 60, show_spinner="Fetching live + 6-day forecast wind data...")
def fetch_weather_for_grids(grid_coords: list[tuple[float, float]]) -> dict:
    results = {}
    total_days = FORECAST_DAYS_AHEAD + 1
    for lat, lon in grid_coords:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current_weather=true"
            "&hourly=windspeed_10m"
            "&daily=windspeed_10m_max,winddirection_10m_dominant"
            f"&forecast_days={total_days}"
            "&windspeed_unit=kmh&timezone=auto"
        )
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            results[(lat, lon)] = {
                "current": data["current_weather"]["windspeed"],
                "direction": data["current_weather"]["winddirection"],
                "obs_time": data["current_weather"]["time"],
                "hourly_times": data["hourly"]["time"][:24],
                "hourly_speeds": data["hourly"]["windspeed_10m"][:24],
                "hourly_all_speeds": data["hourly"]["windspeed_10m"],
                "hourly_all_times": data["hourly"]["time"],
                "daily_times": data["daily"]["time"],
                "daily_max": data["daily"]["windspeed_10m_max"],
                "daily_dir": data["daily"]["winddirection_10m_dominant"],
            }
        except Exception:
            results[(lat, lon)] = None
        time.sleep(0.5)
    return results


unique_grids = list(
    base_df[["grid_lat", "grid_lon"]].drop_duplicates().itertuples(index=False, name=None)
)
weather_lookup = fetch_weather_for_grids(unique_grids)

sample_weather = next((w for w in weather_lookup.values() if w), None)
if sample_weather is None:
    st.error("Couldn't fetch weather for any grid zone. Check your internet connection.")
    st.stop()

# One row per grid zone: wind_0/dir_0 = live, wind_1..6/dir_1..6 = forecast days
grid_rows = []
for (glat, glon), w in weather_lookup.items():
    if not w:
        continue
    row = {"grid_lat": glat, "grid_lon": glon, "wind_0": w["current"], "dir_0": w["direction"]}
    for i in range(1, FORECAST_DAYS_AHEAD + 1):
        row[f"wind_{i}"] = w["daily_max"][i]
        row[f"dir_{i}"] = w["daily_dir"][i]
    grid_rows.append(row)
grid_df = pd.DataFrame(grid_rows)

# ===========================================================
# LAYOUT SKELETON — header on top, main in the middle, slider at the bottom.
# The slider is filled first so the other sections know the selected day.
# ===========================================================
header_box = st.container()
main_box = st.container()
time_box = st.container()

daily_dates = sample_weather["daily_times"]
day_labels = ["Now"] + [pd.to_datetime(d).strftime("%a %d %b") for d in daily_dates[1:]]

# ---------- Auto-play: step the lead-time slider on a timer ----------
PLAY_SPEEDS = {"Slow (12 s)": 12, "Normal (8 s)": 8, "Fast (5 s)": 5}
st.sidebar.header("Auto-play")
speed_choice = st.sidebar.selectbox("Time per day", list(PLAY_SPEEDS), index=1)
playing = st.session_state.get("playing", False)

if st.session_state.get("lead_time") not in day_labels:  # first run, or the date rolled over
    st.session_state["lead_time"] = day_labels[0]

if playing:
    tick = st_autorefresh(interval=PLAY_SPEEDS[speed_choice] * 1000, key="play_tick")
    if tick > st.session_state.get("last_tick", 0):
        cur = day_labels.index(st.session_state["lead_time"])
        st.session_state["lead_time"] = day_labels[(cur + 1) % len(day_labels)]  # day 7 -> back to Now
    st.session_state["last_tick"] = tick
else:
    st.session_state["last_tick"] = 0


def _toggle_play():
    st.session_state["playing"] = not st.session_state.get("playing", False)


with time_box:
    st.markdown('<div class="lbl">Lead time</div>', unsafe_allow_html=True)
    play_col, slider_col = st.columns([1.3, 8.7])
    with play_col:
        st.button("⏸ Pause" if playing else "▶ Play", key="play_btn",
                  on_click=_toggle_play, use_container_width=True)
    with slider_col:
        selected_label = st.select_slider(
            "Lead time", options=day_labels, key="lead_time", label_visibility="collapsed"
        )
        sel_i = day_labels.index(selected_label)
        n_ticks = len(day_labels)
        ticks_html = ""
        for i in range(n_ticks):
            dt = pd.to_datetime(daily_dates[i])
            top = "Now" if i == 0 else dt.strftime("%a")
            ticks_html += (
                f'<div class="lead-tick{" sel" if i == sel_i else ""}" '
                f'style="left:{i / (n_ticks - 1) * 100:.3f}%">'
                f'<span class="tk"></span>{top}<br>{dt.strftime("%d %b")}</div>'
            )
        st.markdown(f'<div class="lead-axis">{ticks_html}</div>', unsafe_allow_html=True)
selected_idx = day_labels.index(selected_label)
obs_txt = pd.to_datetime(sample_weather["obs_time"]).strftime("%a %d %b %H:%M")
valid_text = (
    f"Live wind data as of {obs_txt} MYT · auto-refresh every {REFRESH_MINUTES} min"
    if selected_idx == 0
    else f"Valid {selected_label} · lead +{selected_idx} d · daily max wind"
)

# ===========================================================
# STEP 3 — Attach selected-day wind + 3-tier status to every tree (vectorised)
# ===========================================================
tree_df = base_df.merge(grid_df, on=["grid_lat", "grid_lon"], how="inner")
tree_df["Current Wind Speed (kmh)"] = tree_df["wind_0"]
tree_df["Display Wind Speed (kmh)"] = tree_df[f"wind_{selected_idx}"]
tree_df = tree_df.dropna(subset=["Display Wind Speed (kmh)"]).copy()

crit = tree_df["Critical Wind Speed [kmh]"]
wind = tree_df["Display Wind Speed (kmh)"]
tree_df["Status"] = np.where(
    wind >= crit, "DANGER", np.where(wind >= YELLOW_THRESHOLD_RATIO * crit, "AT RISK", "SAFE")
)

# ===========================================================
# STEP 4 — Sidebar: search, filters, refresh
# ===========================================================
st.sidebar.header("Search & Filter")
search_id = st.sidebar.text_input("Search by Tree ID")
selected_precincts = st.sidebar.multiselect(
    "Filter by Precinct", sorted(tree_df["Precint"].dropna().unique())
)
status_filter = st.sidebar.multiselect(
    "Filter by Status", ["SAFE", "AT RISK", "DANGER"], default=["SAFE", "AT RISK", "DANGER"]
)
show_wind_arrows = st.sidebar.checkbox("Show wind direction arrows", value=True)
show_borders = st.sidebar.checkbox("Show precinct borders", value=True)
if st.sidebar.button("🔄 Refresh live + forecast data"):
    fetch_weather_for_grids.clear()
    st.rerun()
st.sidebar.caption(
    f"{len(base_df):,} trees → {len(unique_grids)} grid zones for weather queries."
)

filtered_df = tree_df.copy()
if search_id:
    filtered_df = filtered_df[
        filtered_df["Tree ID"].astype(str).str.contains(search_id, case=False)
    ]
if selected_precincts:
    filtered_df = filtered_df[filtered_df["Precint"].isin(selected_precincts)]
filtered_df = filtered_df[filtered_df["Status"].isin(status_filter)]

# ===========================================================
# STEP 5 — Header + basemap toggle
# ===========================================================
with header_box:
    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown(
            f'<p class="hdr-title">🌳 Smart Tree Management · Wind Risk · Putrajaya</p>'
            f'<p class="hdr-sub">{valid_text}</p>',
            unsafe_allow_html=True,
        )
        components.html(
            '<div id="c" style="font-family:Consolas,monospace;font-size:13px;color:#22b8e0;"></div>'
            '<script>function t(){document.getElementById("c").textContent="🕒 "+'
            'new Date().toLocaleString("en-GB",{timeZone:"Asia/Kuala_Lumpur",weekday:"short",'
            'day:"2-digit",month:"short",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false})+" MYT";}'
            't();setInterval(t,1000);</script>',
            height=24,
        )
    with h2:
        basemap = st.radio("Basemap", ["Dark", "Satellite"], horizontal=True, index=1,
                           label_visibility="collapsed")

# ===========================================================
# STEP 6 — Main area: map (left) + tree detail panel (right)
# ===========================================================
with main_box:
    left, right = st.columns([2.6, 1])

    # ---------------- LEFT: KPIs + map ----------------
    with left:
        def kpi(label, value, sub="", color="#2a3d5e"):
            return (
                f'<div class="kpi" style="border-left:3px solid {color}">'
                f'<div class="kpi-l">{label}</div><div class="kpi-v">{value}</div>'
                f'<div class="kpi-s">{sub}</div></div>'
            )

        total_n = len(filtered_df)
        n_safe = int((filtered_df["Status"] == "SAFE").sum())
        n_risk = int((filtered_df["Status"] == "AT RISK").sum())
        n_danger = int((filtered_df["Status"] == "DANGER").sum())
        pct = lambda n: f"{(n / total_n * 100):.1f}% of trees" if total_n else "—"

        if filtered_df.empty:
            wind_v, wind_s = "—", "no trees in view"
        else:
            wind_v = f'{filtered_df["Display Wind Speed (kmh)"].mean():.1f} <small>km/h</small>'
            wind_s = f'peak {filtered_df["Display Wind Speed (kmh)"].max():.1f} km/h'
        wind_l = "💨 Avg wind" if selected_idx == 0 else "💨 Avg max wind"

        st.markdown(
            '<div class="kpi-grid">'
            + kpi(wind_l, wind_v, wind_s, ACCENT)
            + kpi("Total trees", f"{total_n:,}", "in current view")
            + kpi("Safe", f"{n_safe:,}", pct(n_safe), STATUS_COLORS["SAFE"])
            + kpi("At risk", f"{n_risk:,}", pct(n_risk), STATUS_COLORS["AT RISK"])
            + kpi("Danger", f"{n_danger:,}", pct(n_danger), STATUS_COLORS["DANGER"])
            + "</div>",
            unsafe_allow_html=True,
        )

        max_markers = 2000 if playing else MAX_MARKERS_ON_MAP  # lighter map while auto-playing
        map_render_df = filtered_df.copy()
        if len(map_render_df) > max_markers:
            map_render_df["_priority"] = map_render_df["Status"].map(STATUS_PRIORITY)
            map_render_df = (
                map_render_df.sort_values("_priority")
                .groupby("_priority", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max_markers // 3), random_state=1))
            )
            st.caption(
                f"Map shows {len(map_render_df):,} of {len(filtered_df):,} trees "
                "(danger / at-risk first). Pick a Precinct in the sidebar to see every tree in an area."
                + (" Pause auto-play for the fuller map." if playing else "")
            )

        if map_render_df.empty:
            st.warning("No trees match the current filters.")
        else:
            m = folium.Map(
                location=[map_render_df["Latitude"].mean(), map_render_df["Longitude"].mean()],
                zoom_start=13,
                tiles=None,
            )
            if basemap == "Satellite":
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery", overlay=False, control=False,
                ).add_to(m)
            else:
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri Dark Gray Canvas", overlay=False, control=False,
                    max_zoom=19, max_native_zoom=16,
                ).add_to(m)

            if show_borders:
                border_list = load_precinct_borders(
                    base_df[["Precint", "Latitude", "Longitude"]],
                    os.path.getmtime(BOUNDARY_FILE) if os.path.exists(BOUNDARY_FILE) else 0.0,
                )
                known = {s.upper() for s in base_df["Precint"].dropna().astype(str).unique()}
                wanted = {s.upper() for s in selected_precincts}
                pstats = tree_df.assign(P=tree_df["Precint"].astype(str).str.upper()).groupby(
                    ["P", "Status"]).size().unstack(fill_value=0)
                for k, b in enumerate(border_list):
                    key = b["name"].upper()
                    if wanted and key in known and key not in wanted:
                        continue  # a precinct filter is active: only outline the chosen ones
                    color = PRECINCT_COLORS[k % len(PRECINCT_COLORS)]
                    if key in pstats.index:
                        r_ = pstats.loc[key]
                        tip = (
                            f"<b>{b['name']}</b><br>{int(r_.sum()):,} trees<br>"
                            f"At risk: {int(r_.get('AT RISK', 0)):,} · Danger: {int(r_.get('DANGER', 0)):,}"
                        )
                    else:
                        tip = f"<b>{b['name']}</b>"
                    folium.GeoJson(
                        {"type": "Feature", "geometry": b["geometry"], "properties": {}},
                        style_function=lambda _f, c=color: {
                            "color": c, "weight": 2.2, "fillColor": c, "fillOpacity": 0.06,
                        },
                        tooltip=folium.Tooltip(tip, sticky=True),
                    ).add_to(m)
                    short = b["name"].upper().replace("PRESINT ", "P").replace("PRECINCT ", "P")
                    folium.Marker(
                        location=[b["lat"], b["lon"]],
                        icon=folium.DivIcon(
                            html=(
                                f'<div style="color:{color}; font:700 12px sans-serif; white-space:nowrap; '
                                f'pointer-events:none; transform:translate(-50%,-50%); '
                                f'text-shadow:0 0 3px #000, 0 0 3px #000;">{short}</div>'
                            ),
                            icon_size=(0, 0),
                        ),
                        interactive=False,
                    ).add_to(m)

            wind_label = "Live wind" if selected_idx == 0 else f"Forecast max wind ({selected_label})"
            for _, row in map_render_df.iterrows():
                popup_html = (
                    f"<b>Tree ID:</b> {row['Tree ID']}<br>"
                    f"<b>Status ({selected_label}):</b> {row['Status']}<br>"
                    f"<b>Precinct:</b> {row.get('Precint', 'N/A')}<br>"
                    f"<b>Street:</b> {row.get('Street Name And Number', 'N/A')}<br>"
                    f"<b>Critical wind speed (TSI threshold):</b> "
                    f"{row['Critical Wind Speed [kmh]']:.1f} km/h<br>"
                    f"<b>{wind_label}:</b> {row['Display Wind Speed (kmh)']:.1f} km/h<br>"
                    f"<b>Trunk lean angle:</b> {row.get('Trunk Lean Angle [°]', 'N/A')}°"
                )
                folium.CircleMarker(
                    location=[row["Latitude"], row["Longitude"]],
                    radius=4,
                    color=STATUS_COLORS[row["Status"]],
                    fill=True,
                    fill_color=STATUS_COLORS[row["Status"]],
                    fill_opacity=0.9,
                    weight=1,
                    popup=folium.Popup(popup_html, max_width=260),
                ).add_to(m)

            # Wind arrows: now work for live AND forecast days (daily dominant direction).
            # Meteorological direction = where wind comes FROM, so +180° points the way it blows.
            if show_wind_arrows:
                centroids = (
                    map_render_df.groupby(["grid_lat", "grid_lon"])[["Latitude", "Longitude"]]
                    .mean().reset_index()
                    .merge(grid_df[["grid_lat", "grid_lon", f"dir_{selected_idx}", f"wind_{selected_idx}"]],
                           on=["grid_lat", "grid_lon"])
                )
                for _, g in centroids.iterrows():
                    d_from = g[f"dir_{selected_idx}"]
                    if pd.isna(d_from):
                        continue
                    arrow = folium.DivIcon(
                        html=(
                            f'<div style="transform: rotate({d_from + 180}deg); font-size:24px; '
                            f'color:{ACCENT}; text-shadow:0 0 4px #000; text-align:center;">&#8593;</div>'
                        ),
                        icon_size=(24, 24), icon_anchor=(12, 12),
                    )
                    folium.Marker(
                        location=[g["Latitude"], g["Longitude"]],
                        icon=arrow,
                        tooltip=f"Wind from {d_from:.0f}° · {g[f'wind_{selected_idx}']:.1f} km/h",
                    ).add_to(m)

            st_folium(m, use_container_width=True, height=560, returned_objects=[])
            st.caption(
                "🟢 Safe   🟡 At Risk (80–99% of critical speed)   🔴 Danger (≥ critical speed)   "
                "· cyan arrows point the way the wind is blowing · coloured outlines = precincts (P2 = Presint 2)."
            )

    # ---------------- RIGHT: tree detail + warnings ----------------
    with right:
        with st.container(border=True):
            st.markdown('<div class="lbl">Selected tree</div>', unsafe_allow_html=True)
            ranked = filtered_df.assign(_p=filtered_df["Status"].map(STATUS_PRIORITY)).sort_values(
                ["_p", "Tree ID"]
            )
            options = ranked["Tree ID"].astype(str).head(300).tolist()
            if not options:
                st.info("No trees match the current filters.")
            else:
                picked_id = st.selectbox(
                    "Tree", options, label_visibility="collapsed",
                    help="Shows the 300 highest-risk matching trees. Use the sidebar search for a specific one.",
                )
                prow = filtered_df[filtered_df["Tree ID"].astype(str) == picked_id].iloc[0]
                w = weather_lookup.get((prow["grid_lat"], prow["grid_lon"]))
                critical = float(prow["Critical Wind Speed [kmh]"])
                color = STATUS_COLORS[prow["Status"]]

                st.markdown(
                    f'<span class="badge" style="background:{color}">{prow["Status"]}</span> '
                    f'<span class="stat-sub">&nbsp;{prow.get("Precint", "N/A")} · '
                    f'{prow.get("Street Name And Number", "N/A")}</span>',
                    unsafe_allow_html=True,
                )

                daily_max = [x for x in w["daily_max"]] if w else []
                peak = max(daily_max) if daily_max else float("nan")
                days_danger = int(sum(1 for x in daily_max if x is not None and x >= critical))

                sel_wind = float(prow["Display Wind Speed (kmh)"])
                s1, s2, s3 = st.columns(3)
                s1.markdown(f'<div class="stat-big">{critical:.0f}</div><div class="stat-sub">Critical km/h</div>',
                            unsafe_allow_html=True)
                s2.markdown(
                    f'<div class="stat-big">{sel_wind:.1f}</div>'
                    f'<div class="stat-sub">{"Wind now km/h" if selected_idx == 0 else "Day max wind km/h"}</div>',
                    unsafe_allow_html=True)
                s3.markdown(f'<div class="stat-big">{peak:.0f}</div><div class="stat-sub">7-day peak km/h</div>',
                            unsafe_allow_html=True)
                lean = prow.get("Trunk Lean Angle [°]", "N/A")
                st.markdown(
                    f'<div class="stat-sub">Days ≥ critical: {days_danger} · Trunk lean angle: {lean}°</div>',
                    unsafe_allow_html=True)

                if w:
                    # --- Hourly wind for the selected day (follows the lead-time slider) ---
                    h_a, h_b = 24 * selected_idx, 24 * (selected_idx + 1)
                    h_times = w["hourly_all_times"][h_a:h_b]
                    h_speeds = w["hourly_all_speeds"][h_a:h_b]
                    hourly_title = "Today" if selected_idx == 0 else selected_label
                    st.markdown(f'<div class="lbl" style="margin-top:10px">{hourly_title} · hourly wind</div>',
                                unsafe_allow_html=True)
                    hdf = pd.DataFrame({"Time": pd.to_datetime(h_times), "Wind": h_speeds})
                    ymax = max(hdf["Wind"].max(), critical) * 1.15
                    area = alt.Chart(hdf).mark_area(
                        opacity=0.45, color=ACCENT, line={"color": ACCENT}
                    ).encode(
                        x=alt.X("Time:T", title=None),
                        y=alt.Y("Wind:Q", title="km/h", scale=alt.Scale(domain=[0, ymax])),
                    )
                    rule = alt.Chart(pd.DataFrame({"y": [critical]})).mark_rule(
                        color="#e5393a", strokeDash=[6, 4]
                    ).encode(y="y:Q")
                    st.altair_chart((area + rule).properties(height=150), use_container_width=True)

                    # --- Daily (today + 6 days), bars coloured by tree status that day ---
                    st.markdown('<div class="lbl">Today + 6 days · daily max wind</div>',
                                unsafe_allow_html=True)
                    ddf = pd.DataFrame({
                        "Day": ["Today"] + [pd.to_datetime(d).strftime("%a %d") for d in w["daily_times"][1:]],
                        "Wind": w["daily_max"],
                    })
                    ddf["Sel"] = [i == selected_idx for i in range(len(ddf))]
                    ddf["Status"] = np.where(
                        ddf["Wind"] >= critical, "DANGER",
                        np.where(ddf["Wind"] >= YELLOW_THRESHOLD_RATIO * critical, "AT RISK", "SAFE"),
                    )
                    ymax2 = max(ddf["Wind"].max(), critical) * 1.15
                    bars = alt.Chart(ddf).mark_bar().encode(
                        opacity=alt.condition(alt.datum.Sel, alt.value(1.0), alt.value(0.4)),
                        x=alt.X("Day:N", sort=None, title=None),
                        y=alt.Y("Wind:Q", title="km/h", scale=alt.Scale(domain=[0, ymax2])),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
                            legend=None,
                        ),
                    )
                    rule2 = alt.Chart(pd.DataFrame({"y": [critical]})).mark_rule(
                        color="#e5393a", strokeDash=[6, 4]
                    ).encode(y="y:Q")
                    st.altair_chart((bars + rule2).properties(height=150), use_container_width=True)
                else:
                    st.info("No forecast data for this tree's grid zone.")

        with st.container(border=True):
            st.markdown('<div class="lbl">Warnings in view</div>', unsafe_allow_html=True)
            danger_view = filtered_df[filtered_df["Status"] == "DANGER"]
            if danger_view.empty:
                st.markdown(
                    f'<div class="ok-box"><b>No trees in danger</b><br>{selected_label} · current filters</div>',
                    unsafe_allow_html=True,
                )
            else:
                by_precinct = (
                    danger_view.groupby(danger_view["Precint"].fillna("Unknown"))
                    .size().sort_values(ascending=False).head(5)
                )
                lines = "<br>".join(f"{p}: <b>{n:,}</b> trees" for p, n in by_precinct.items())
                st.markdown(
                    f'<div class="warn-box"><b>⚠ Trees above critical wind speed</b><br>'
                    f'{len(danger_view):,} trees · {selected_label}<br><br>{lines}</div>',
                    unsafe_allow_html=True,
                )

# ===========================================================
# STEP 7 — Danger table
# ===========================================================
st.subheader(f"Trees in Danger — {selected_label}")
danger_df = filtered_df[filtered_df["Status"] == "DANGER"]
if danger_df.empty:
    st.success("No trees in the danger zone for this day.")
else:
    cols = [c for c in ["Tree ID", "Precint", "Street Name And Number",
                         "Critical Wind Speed [kmh]", "Display Wind Speed (kmh)",
                         "Trunk Lean Angle [°]", "Status"] if c in danger_df.columns]
    st.dataframe(danger_df[cols], use_container_width=True)

# ===========================================================
# STEP 8 — Rich PDF report (charts, averages, 7-day outlook) + CSV download
# ===========================================================
NAVY = (11, 18, 32)
ACCENT_RGB = (34, 184, 224)
GREY = (110, 125, 145)
RGB_STATUS = {"SAFE": (31, 184, 90), "AT RISK": (242, 194, 0), "DANGER": (229, 57, 58)}
CRIT_COL = "Critical Wind Speed [kmh]"


def pdf_safe(text) -> str:
    """Built-in PDF fonts only support latin-1, so swap or replace anything else."""
    s = str(text)
    for a, b in {"≥": ">=", "≤": "<=", "–": "-", "—": "-", "·": "-", "’": "'", "“": '"', "”": '"'}.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def fmt_num(v, digits=1, suffix=""):
    try:
        if v is None or pd.isna(v):
            return "N/A"
        return f"{float(v):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def weighted_day_means(scope_df: pd.DataFrame, weather_lookup: dict, n_days: int) -> list:
    """Tree-weighted average of the 24 hourly wind values of each day (index 0 = today)."""
    counts = scope_df.groupby(["grid_lat", "grid_lon"]).size()
    num = np.zeros(n_days)
    den = np.zeros(n_days)
    for key, n in counts.items():
        w = weather_lookup.get(key)
        if not w:
            continue
        arr = np.array(w.get("hourly_all_speeds", []), dtype=float)
        for i in range(n_days):
            seg = arr[24 * i: 24 * (i + 1)]
            if seg.size and not np.all(np.isnan(seg)):
                num[i] += np.nanmean(seg) * n
                den[i] += n
    return [num[i] / den[i] if den[i] else float("nan") for i in range(n_days)]


def status_counts_for_day(scope_df: pd.DataFrame, i: int) -> dict:
    w = scope_df[f"wind_{i}"].to_numpy(dtype=float)
    c = scope_df[CRIT_COL].to_numpy(dtype=float)
    valid = ~np.isnan(w)
    danger = int(((w >= c) & valid).sum())
    risk = int(((w >= YELLOW_THRESHOLD_RATIO * c) & (w < c) & valid).sum())
    return {"SAFE": int(valid.sum()) - danger - risk, "AT RISK": risk, "DANGER": danger}


# ---------------- charts (matplotlib -> PNG in memory) ----------------
def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def chart_status_donut(counts: dict, title: str) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    total = sum(counts.values())
    if total == 0:
        ax.text(0.5, 0.5, "No trees in scope", ha="center", va="center")
        ax.axis("off")
    else:
        order = ["SAFE", "AT RISK", "DANGER"]
        wedges, _ = ax.pie(
            [counts[k] for k in order],
            colors=[STATUS_COLORS[k] for k in order],
            startangle=90, counterclock=False,
            wedgeprops=dict(width=0.38, edgecolor="white"),
        )
        ax.text(0, 0, f"{total:,}\ntrees", ha="center", va="center", fontsize=11, fontweight="bold")
        fig.legend(
            wedges,
            [f"{k.title()}: {counts[k]:,} ({counts[k] / total * 100:.1f}%)" for k in order],
            loc="lower center", ncol=3, frameon=False, fontsize=7.5,
        )
    ax.set_title(title, fontsize=10, fontweight="bold")
    fig.subplots_adjust(bottom=0.17, top=0.88)
    return _png(fig)


def chart_precincts(scope_df: pd.DataFrame, title: str) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    risk = scope_df[scope_df["Status"] != "SAFE"]
    if risk.empty:
        ax.text(0.5, 0.5, "No at-risk or danger trees\nfor this day", ha="center", va="center",
                fontsize=10, color="#44546a")
        ax.axis("off")
    else:
        pv = (
            risk.assign(P=risk["Precint"].fillna("Unknown"))
            .groupby(["P", "Status"]).size().unstack(fill_value=0)
        )
        for c in ["AT RISK", "DANGER"]:
            if c not in pv.columns:
                pv[c] = 0
        pv["tot"] = pv["AT RISK"] + pv["DANGER"]
        pv = pv.sort_values("tot", ascending=True).tail(8)
        ax.barh(pv.index, pv["AT RISK"], color=STATUS_COLORS["AT RISK"], label="At risk")
        ax.barh(pv.index, pv["DANGER"], left=pv["AT RISK"], color=STATUS_COLORS["DANGER"], label="Danger")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        ax.tick_params(labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Trees", fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _png(fig)


def chart_outlook(labels, avg_vals, peak_vals, weak_limit) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(labels))
    ax.bar(x, avg_vals, color=ACCENT, alpha=0.85, label="Average wind")
    ax.plot(x, peak_vals, color="#12203a", marker="o", linewidth=1.6, markersize=4, label="Peak wind")
    ax.axhline(weak_limit, color="#e5393a", linestyle="--", linewidth=1.2,
               label=f"Weakest 5% of trees ({weak_limit:.0f} km/h)")
    top = np.nanmax(np.array(list(peak_vals) + [weak_limit], dtype=float))
    ax.set_ylim(0, top * 1.45)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_ylabel("km/h", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Wind outlook (Now + 6 days)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _png(fig)


def chart_counts(labels, risk_counts, danger_counts) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(labels))
    ax.bar(x, risk_counts, color=STATUS_COLORS["AT RISK"], label="At risk")
    ax.bar(x, danger_counts, bottom=risk_counts, color=STATUS_COLORS["DANGER"], label="Danger")
    if sum(risk_counts) + sum(danger_counts) == 0:
        ax.set_ylim(0, 1)
        ax.text(0.5, 0.5, "No trees at risk or in danger\nin the 7-day outlook",
                transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color="#44546a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_ylabel("Trees", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Trees at risk / in danger per day", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _png(fig)


# ---------------- the PDF itself ----------------
class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 8, f"Putrajaya Smart Tree Management - Wind Risk Report - Page {self.page_no()}/{{nb}}",
                  align="C")


def build_pdf_report(scope_df, weather_lookup, day_labels, selected_idx, precincts_filter, search_id) -> bytes:
    sel_label = day_labels[selected_idx]
    n_days = len(day_labels)
    total = len(scope_df)

    # ----- numbers -----
    counts_sel = status_counts_for_day(scope_df, selected_idx)
    per_day = [status_counts_for_day(scope_df, i) for i in range(n_days)]
    day_means = weighted_day_means(scope_df, weather_lookup, n_days)
    live_avg = float(np.nanmean(scope_df["wind_0"]))
    avg_series = [live_avg] + day_means[1:]
    peak_series = [float(np.nanmax(scope_df[f"wind_{i}"])) for i in range(n_days)]
    avg_sel = float(np.nanmean(scope_df[f"wind_{selected_idx}"]))
    peak_sel = peak_series[selected_idx]
    weak_limit = float(np.percentile(scope_df[CRIT_COL].to_numpy(dtype=float), 5))

    ranked = scope_df.assign(_ratio=scope_df[f"wind_{selected_idx}"] / scope_df[CRIT_COL]).sort_values(
        "_ratio", ascending=False
    )
    closest = ranked.iloc[0]

    # ----- key findings text -----
    findings = [
        f"For {sel_label}: {counts_sel['SAFE']:,} of {total:,} trees are SAFE "
        f"({counts_sel['SAFE'] / total * 100:.1f}%), {counts_sel['AT RISK']:,} are AT RISK and "
        f"{counts_sel['DANGER']:,} are in DANGER.",
        f"Average wind speed is {avg_sel:.1f} km/h with a peak of {peak_sel:.1f} km/h"
        + (" (live reading)." if selected_idx == 0 else " (forecast daily maximum)."),
    ]
    if day_means[selected_idx] == day_means[selected_idx]:  # not NaN
        findings.append(f"The average over the 24 hours of {sel_label} is {day_means[selected_idx]:.1f} km/h.")
    flagged = [per_day[i]["AT RISK"] + per_day[i]["DANGER"] for i in range(n_days)]
    if max(flagged) == 0:
        findings.append("No trees are projected to reach AT RISK or DANGER levels during the 7-day outlook.")
    else:
        worst = int(np.argmax(flagged))
        findings.append(
            f"Highest-risk day in the outlook: {day_labels[worst]} "
            f"({per_day[worst]['AT RISK']:,} at risk, {per_day[worst]['DANGER']:,} in danger)."
        )
    windiest = 1 + int(np.nanargmax(peak_series[1:])) if n_days > 1 else 0
    findings.append(f"Windiest forecast day: {day_labels[windiest]} (peak {peak_series[windiest]:.1f} km/h).")
    findings.append(
        f"Closest tree to its limit: Tree {closest['Tree ID']} at {closest['_ratio'] * 100:.0f}% of its "
        f"{closest[CRIT_COL]:.0f} km/h critical speed."
    )
    flagged_now = scope_df[scope_df["Status"] != "SAFE"]
    if not flagged_now.empty:
        top_p = flagged_now["Precint"].fillna("Unknown").value_counts().idxmax()
        findings.append(f"Precinct with the most flagged trees on {sel_label}: {top_p}.")

    # ----- PDF scaffolding -----
    pdf = ReportPDF()
    pdf.alias_nb_pages()
    pdf.set_margins(10, 10, 10)
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()

    def ensure(h):
        if pdf.get_y() + h > pdf.h - 18:
            pdf.add_page()

    def h2(text):
        ensure(16)
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*NAVY)
        pdf.cell(0, 7, pdf_safe(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(*ACCENT_RGB)
        pdf.set_line_width(0.5)
        y = pdf.get_y()
        pdf.line(10, y, 200, y)
        pdf.ln(2.5)

    def kpi_row(items):
        ensure(24)
        n = len(items)
        gap = 3
        w = (190 - gap * (n - 1)) / n
        y0 = pdf.get_y()
        for i, (label, value, sub, color) in enumerate(items):
            x = 10 + i * (w + gap)
            pdf.set_fill_color(244, 247, 251)
            pdf.set_draw_color(220, 228, 238)
            pdf.set_line_width(0.2)
            pdf.rect(x, y0, w, 19, "DF")
            pdf.set_fill_color(*color)
            pdf.rect(x, y0, 1.6, 19, "F")
            pdf.set_xy(x + 3, y0 + 1.5)
            pdf.set_font("Helvetica", "", 7)
            pdf.set_text_color(*GREY)
            pdf.cell(w - 4, 4, pdf_safe(label.upper()))
            pdf.set_xy(x + 3, y0 + 6)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(*NAVY)
            pdf.cell(w - 4, 7, pdf_safe(value))
            pdf.set_xy(x + 3, y0 + 13.5)
            pdf.set_font("Helvetica", "", 7)
            pdf.set_text_color(*GREY)
            pdf.cell(w - 4, 4, pdf_safe(sub))
        pdf.set_y(y0 + 22)

    def table(headers, rows, widths, status_col=None):
        def header():
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_fill_color(*NAVY)
            pdf.set_text_color(255, 255, 255)
            for h, wd in zip(headers, widths):
                pdf.cell(wd, 7, pdf_safe(h), border=0, fill=True, align="C")
            pdf.ln()

        ensure(20)
        header()
        pdf.set_font("Helvetica", "", 8)
        for r_i, row in enumerate(rows):
            if pdf.get_y() + 6.5 > pdf.h - 18:
                pdf.add_page()
                header()
                pdf.set_font("Helvetica", "", 8)
            pdf.set_fill_color(*((247, 249, 252) if r_i % 2 == 0 else (255, 255, 255)))
            for c_i, (val, wd) in enumerate(zip(row, widths)):
                if status_col is not None and c_i == status_col and str(val) in RGB_STATUS:
                    pdf.set_text_color(*RGB_STATUS[str(val)])
                    pdf.set_font("Helvetica", "B", 8)
                else:
                    pdf.set_text_color(30, 40, 55)
                    pdf.set_font("Helvetica", "", 8)
                pdf.cell(wd, 6.5, pdf_safe(val), border=0, fill=True, align="C" if c_i != 2 else "L")
            pdf.ln()
        pdf.ln(2)

    def two_images(left, right):
        ensure(64)
        y = pdf.get_y()
        pdf.image(left, x=10, y=y, w=93)
        pdf.image(right, x=107, y=y, w=93)
        pdf.set_y(y + 62)

    # ----- banner -----
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_xy(10, 8)
    pdf.set_font("Helvetica", "B", 19)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "Putrajaya Tree Wind Risk Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(10)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*ACCENT_RGB)
    pdf.cell(0, 6, pdf_safe(
        f"Conditions shown for: {sel_label}   |   Generated {now_my().strftime('%d %b %Y, %H:%M')} MYT"
    ))
    pdf.set_y(34)

    scope_txt = "All precincts" if not precincts_filter else "Precincts: " + ", ".join(map(str, precincts_filter))
    if search_id:
        scope_txt += f"   |   Tree ID search: {search_id}"
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*GREY)
    pdf.cell(0, 5, pdf_safe(f"Scope: {scope_txt}   |   Trees analysed: {total:,}"), new_x="LMARGIN", new_y="NEXT")

    # ----- 1. summary -----
    h2("1. Executive summary")
    pct = lambda n: f"{n / total * 100:.1f}% of trees"
    kpi_row([
        ("Total trees", f"{total:,}", "in report scope", ACCENT_RGB),
        ("Safe", f"{counts_sel['SAFE']:,}", pct(counts_sel["SAFE"]), RGB_STATUS["SAFE"]),
        ("At risk", f"{counts_sel['AT RISK']:,}", pct(counts_sel["AT RISK"]), RGB_STATUS["AT RISK"]),
        ("Danger", f"{counts_sel['DANGER']:,}", pct(counts_sel["DANGER"]), RGB_STATUS["DANGER"]),
    ])
    kpi_row([
        ("Avg wind (live)" if selected_idx == 0 else "Avg max wind", f"{avg_sel:.1f} km/h", sel_label, ACCENT_RGB),
        ("Peak wind", f"{peak_sel:.1f} km/h", "highest zone value", ACCENT_RGB),
        ("24h average", fmt_num(day_means[selected_idx], 1, " km/h"), "mean of hourly forecast", ACCENT_RGB),
        ("Weak-tree limit", f"{weak_limit:.0f} km/h", "weakest 5% of trees", RGB_STATUS["DANGER"]),
    ])

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*NAVY)
    pdf.cell(0, 6, "Key findings", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 40, 55)
    for line in findings:
        ensure(10)
        pdf.set_x(12)
        pdf.multi_cell(186, 5, pdf_safe("- " + line), new_x="LMARGIN", new_y="NEXT")

    # ----- 2. charts -----
    h2("2. Charts")
    two_images(
        chart_status_donut(counts_sel, f"Tree status - {sel_label}"),
        chart_precincts(scope_df, f"Flagged trees by precinct - {sel_label}"),
    )
    short_labels = day_labels
    two_images(
        chart_outlook(short_labels, avg_series, peak_series, weak_limit),
        chart_counts(short_labels, [d["AT RISK"] for d in per_day], [d["DANGER"] for d in per_day]),
    )

    # ----- 3. outlook table -----
    h2("3. Now + 6-day outlook")
    rows = []
    for i in range(n_days):
        rows.append([
            "Now (live)" if i == 0 else day_labels[i],
            fmt_num(avg_series[i], 1), fmt_num(peak_series[i], 1),
            f"{per_day[i]['SAFE']:,}", f"{per_day[i]['AT RISK']:,}", f"{per_day[i]['DANGER']:,}",
        ])
    table(
        ["Day", "Avg wind (km/h)", "Peak wind (km/h)", "Safe", "At risk", "Danger"],
        rows, [36, 34, 34, 28, 29, 29],
    )
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(
        0, 4,
        "Now = latest live reading. Forecast days: average = mean of the 24 hourly forecasts, peak = daily maximum; "
        "tree status for forecast days uses the daily maximum wind.",
        new_x="LMARGIN", new_y="NEXT",
    )

    # ----- 4. closest trees -----
    h2(f"4. Trees closest to their critical wind speed - {sel_label}")
    top = ranked.head(20)
    rows = []
    for _, r in top.iterrows():
        rows.append([
            r["Tree ID"], r.get("Precint", "N/A") if pd.notna(r.get("Precint")) else "N/A",
            str(r.get("Street Name And Number", "N/A"))[:30],
            fmt_num(r[CRIT_COL], 0), fmt_num(r[f"wind_{selected_idx}"], 1),
            f"{r['_ratio'] * 100:.0f}%", fmt_num(r.get("Trunk Lean Angle [°]"), 1), r["Status"],
        ])
    table(
        ["Tree ID", "Precinct", "Street", "Critical km/h", "Wind km/h", "% of limit", "Lean deg", "Status"],
        rows, [18, 22, 52, 20, 19, 19, 18, 22], status_col=7,
    )
    n_flag = counts_sel["AT RISK"] + counts_sel["DANGER"]
    if n_flag > 20:
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(*GREY)
        pdf.cell(0, 5, pdf_safe(f"Showing 20 of {n_flag:,} flagged trees. Download the CSV for the complete list."),
                 new_x="LMARGIN", new_y="NEXT")

    # ----- 5. methodology -----
    h2("5. Data sources, method and limitations")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(30, 40, 55)
    notes = [
        "Static data: critical wind speed per tree from the Greehill platform export (used as the stability threshold).",
        "Live and forecast wind: Open-Meteo free weather API, 10 m wind speed in km/h.",
        "Trees are grouped into grid zones of about 1.1 km; every tree in a zone receives that zone's wind value, so "
        "results are zone-level estimates, not measurements at each tree.",
        "Status rules: SAFE below 80% of the tree's critical speed, AT RISK from 80% up to the critical speed, "
        "DANGER at or above it.",
        "Forecasts are model output and can change; refresh the dashboard for the latest values.",
    ]
    for n in notes:
        ensure(10)
        pdf.set_x(12)
        pdf.multi_cell(186, 4.6, pdf_safe("- " + n), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


# --- UI ---
st.subheader("Download Report")

# Report covers the chosen precincts/search but ignores the Status filter, so it always shows the full picture
scope_df = tree_df.copy()
if search_id:
    scope_df = scope_df[scope_df["Tree ID"].astype(str).str.contains(search_id, case=False)]
if selected_precincts:
    scope_df = scope_df[scope_df["Precint"].isin(selected_precincts)]

b1, b2, b3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
with b1:
    if scope_df.empty:
        st.info("No trees in scope for a report.")
    elif st.button("📄 Generate PDF report"):
        with st.spinner("Building report with charts..."):
            st.session_state["pdf_bytes"] = build_pdf_report(
                scope_df, weather_lookup, day_labels, selected_idx, selected_precincts, search_id
            )
            st.session_state["pdf_name"] = f"Tree_Risk_Report_{now_my().strftime('%Y%m%d_%H%M')}.pdf"
            st.session_state["pdf_note"] = f"Report ready for {selected_label} · built {now_my().strftime('%H:%M')} MYT"
with b2:
    if "pdf_bytes" in st.session_state:
        st.download_button(
            "⬇️ Download PDF", data=st.session_state["pdf_bytes"],
            file_name=st.session_state["pdf_name"], mime="application/pdf",
        )
with b3:
    st.download_button(
        "💾 Data as CSV", data=tree_df.to_csv(index=False).encode("utf-8"),
        file_name="Putrajaya_Tree_Status.csv", mime="text/csv",
    )
if "pdf_note" in st.session_state:
    st.caption(st.session_state["pdf_note"] + " · press Generate again after changing the day or filters.")
