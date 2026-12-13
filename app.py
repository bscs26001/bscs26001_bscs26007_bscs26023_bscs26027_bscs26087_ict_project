"""Road safety maps: Toronto road-level crashes and custom data views."""
from pathlib import Path
from html import escape
import re

import pandas as pd
import matplotlib.pyplot as plt
import pydeck as pdk
import streamlit as st

from src.road_view import prepare_geolocated_crashes, read_crash_file
from src.map_generator import (
    categorical_columns, coordinate_records, looks_like_data_dictionary,
    numeric_columns,
)
from src.hotspot_analysis import strongest_hotspot
from src.street_imagery import (
    download_kartaview_image, find_openable_kartaview_photos, refresh_kartaview_photo,
)
from src.image_review import image_review_html

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TORONTO_FILE = DATA / "Motor Vehicle Collisions with KSI Data - 4326.csv"


class NoOpenablePhotosError(Exception):
    """An empty photo search should not be retained in Streamlit's data cache."""


TORONTO_VIEW_BOUNDS = [[-80.1, 43.45], [-78.65, 44.0]]
TORONTO_BASE_ZOOM = 10.3


def top_counts(values, limit=6):
    if values is None:
        return {}
    clean = values.dropna().astype(str).str.strip()
    clean = clean[clean.ne("") & ~clean.str.casefold().isin((
        "nan", "none", "unknown", "n/a", "na", "null", "not available",
        "not recorded", "road not named", "location not named", "unspecified",
    ))]
    return {str(key): int(value) for key, value in clean.value_counts().head(limit).items()}


def dominant_record_value(frame, choices):
    """Return the most common usable value and its count for a column family."""
    if frame is None or frame.empty:
        return None
    field = find_field(frame, choices)
    counts = top_counts(frame[field], limit=1) if field else {}
    if not counts:
        return None
    value, count = next(iter(counts.items()))
    return {"value": value, "count": count}


def dominant_time_window(frame):
    """Summarize clock times in six-hour windows while preserving labeled bins."""
    field = find_field(frame, ("timewindow", "timeofday", "crasthour", "timeofcrash", "hour", "time"))
    if not field or frame.empty:
        return None
    header = re.sub(r"[^a-z0-9]", "", str(field).casefold())
    values = frame[field]
    if "hour" in header:
        hours = pd.to_numeric(values, errors="coerce")
    elif "datetime" in header or ("date" in header and "time" in header):
        parsed = pd.to_datetime(values, errors="coerce")
        hours = parsed.dt.hour
    else:
        # Labels such as "18 to 24" already describe a time window.
        counts = top_counts(values, limit=1)
        if counts:
            value, count = next(iter(counts.items()))
            return {"value": value, "count": count}
        return None
    hours = hours.where(hours.between(0, 23)).dropna()
    if hours.empty:
        return None
    windows = pd.cut(hours, bins=[-1, 5, 11, 17, 23], labels=["00:00–05:59", "06:00–11:59", "12:00–17:59", "18:00–23:59"])
    counts = windows.value_counts()
    if counts.empty:
        return None
    return {"value": str(counts.idxmax()), "count": int(counts.max())}


def focus_from_patterns(patterns):
    text = " ".join(patterns).casefold()
    if any(word in text for word in ("pedestrian", "ped struck", "pedestrian involved")):
        return "Pedestrian Risk"
    if any(word in text for word in ("single vehicle", "single motor", "skid", "rollover", "ran off", "run off")):
        return "Single-Vehicle / Skid"
    if any(word in text for word in (
        "multi-vehicle", "multiple vehicle", "rear-end", "rear end", "angle",
        "sideswipe", "head-on", "head on", "vehicle collision", "two vehicle",
    )):
        return "Multi-Vehicle Crash"
    return "Other"


def find_field(frame, choices):
    """Choose the most likely road, category, or time column from common headers."""
    normalized = {re.sub(r"[^a-z0-9]", "", str(column).casefold()): column for column in frame.columns}
    for choice in choices:
        if choice in normalized:
            return normalized[choice]
    for choice in choices:
        match = next((column for name, column in normalized.items() if choice in name), None)
        if match is not None:
            return match
    return None


def usable_values(values, limit=100):
    clean = values.dropna().astype(str).str.strip()
    excluded = ("nan", "none", "unknown", "n/a", "na", "null", "not available", "not recorded", "road not named", "location not named", "unspecified")
    clean = clean[clean.ne("") & ~clean.str.casefold().isin(excluded)]
    return clean.value_counts().head(limit).index.astype(str).tolist()


def uploaded_choices(values, query="", limit=150):
    """Return usable upload values, searching all values while capping the menu size."""
    clean = values.dropna().astype(str).str.strip()
    excluded = ("nan", "none", "unknown", "n/a", "na", "null", "not available", "not recorded", "road not named", "location not named", "unspecified")
    clean = clean[clean.ne("") & ~clean.str.casefold().isin(excluded)]
    counts = clean.value_counts()
    if limit is None:
        choices = counts.index.astype(str).tolist()
        return sorted(choices, key=str.casefold), len(choices)
    if query.strip():
        needle = query.strip().casefold()
        matches = counts[[needle in str(value).casefold() for value in counts.index]]
        return matches.head(limit).index.astype(str).tolist(), len(matches)
    return counts.head(limit).index.astype(str).tolist(), len(counts)


def upload_column_candidates(frame, kind):
    """Find likely road or crash-type columns in varied user CSV headers."""
    normalized = {column: re.sub(r"[^a-z0-9]", "", str(column).casefold()) for column in frame.columns}
    if kind == "road":
        markers = ("onstreet", "road", "street", "crossstreet", "intersection", "location", "address", "offstreet", "highway", "route")
        priority = ("onstreetname", "roadname", "streetname", "road", "street", "crossstreetname", "crossstreet", "intersection", "address", "location")
    else:
        markers = ("crashtype", "collisiontype", "collisionconfiguration", "impacttype", "injurytype", "severity", "accidentclass", "acclass", "contributingfactor")
        priority = ("crashtype", "collisiontype", "collisionconfiguration", "impacttype", "injurytype", "severity", "accidentclass", "acclass", "contributingfactor")
    candidates = [
        column for column, name in normalized.items()
        if any(marker in name for marker in markers)
        and (kind == "road" or frame[column].nunique(dropna=True) <= 1000)
    ]
    rank = {name: index for index, name in enumerate(priority)}
    candidates.sort(key=lambda column: (min((rank[key] for key in rank if key in normalized[column]), default=len(rank)), str(column).casefold()))
    return candidates


def values_as_years(values, column_name):
    name = re.sub(r"[^a-z0-9]", "", str(column_name).casefold())
    if "year" in name:
        numeric = pd.to_numeric(values, errors="coerce")
        numeric = numeric.where(numeric.between(1800, 2200)).round()
        return numeric.astype("Int64").astype("string")
    return pd.to_datetime(values, errors="coerce").dt.year.astype("Int64").astype("string")


def bounded_map_view(bounds):
    return pdk.View(
        type="MapView",
        controller={
            "dragPan": True,
            "scrollZoom": True,
            "doubleClickZoom": True,
            "dragRotate": False,
            "maxBounds": bounds,
        },
    )


st.set_page_config(page_title="Road safety maps", page_icon="🛣️", layout="wide")


@st.cache_data(max_entries=20, show_spinner="Finding the busiest crash zone…")
def cached_hotspot(records, radius_m):
    return strongest_hotspot(records, radius_m=radius_m)


@st.cache_data(show_spinner="Loading street-level crash records…")
def load_toronto(path, modified):
    with open(path, "rb") as source:
        frame = read_crash_file(source, path)
    return prepare_geolocated_crashes(frame, "Toronto, Canada")


@st.cache_data(ttl=900, max_entries=10, show_spinner="Checking nearby KartaView photos…")
def cached_kartaview_photos(latitude, longitude, radius_m):
    photos = find_openable_kartaview_photos(latitude, longitude, radius_m=radius_m, limit=6)
    if not photos:
        raise NoOpenablePhotosError("No nearby KartaView photos could be opened.")
    return photos


@st.cache_data(ttl=900, max_entries=10, show_spinner="Loading the selected KartaView photo…")
def cached_kartaview_image(photo):
    current = dict(photo)
    try:
        image_bytes, image_type = download_kartaview_image(current)
    except Exception:
        current = refresh_kartaview_photo(current)
        image_bytes, image_type = download_kartaview_image(current)
    return current, image_bytes, image_type


st.markdown("""
<style>
.block-container {max-width: 1320px; padding-top: 1.5rem; padding-bottom: 3rem;}
[data-testid="stAppViewContainer"] {background:radial-gradient(ellipse at 8% 0%,rgba(20,91,91,.44) 0%,transparent 34%),radial-gradient(ellipse at 92% 8%,rgba(153,94,29,.17) 0%,transparent 30%),linear-gradient(145deg,#101e2b 0%,#0c1420 64%,#121b25 100%)!important;}
[data-testid="stHeader"] {background: transparent;}
.road-hero {position:relative; overflow:hidden; padding:1.6rem 1.9rem; margin:0 0 1.1rem; border:1px solid rgba(190,226,229,.3); border-radius:22px; background:linear-gradient(112deg,rgba(18,67,72,.84),rgba(17,31,48,.76) 62%,rgba(91,63,31,.72)); box-shadow:0 18px 52px rgba(0,0,0,.28),inset 0 1px rgba(255,255,255,.15); backdrop-filter:blur(18px) saturate(140%); -webkit-backdrop-filter:blur(18px) saturate(140%);}
.road-hero:after {content:""; position:absolute; inset:0 auto 0 0; width:4px; background:linear-gradient(#52d1bd,#f1b64c,#e65d57); box-shadow:0 0 18px rgba(82,209,189,.45);}
.road-kicker {color:#79dfc4; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:800;}
.road-title {font-size:2.25rem; line-height:1.1; margin:.45rem 0 .5rem; font-weight:800; color:#f2f7f8;}
.road-subtitle {font-size:1rem; color:#c0d0d4; max-width:850px; margin:0;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:.5rem; border-bottom:1px solid rgba(128,177,184,.45); padding:.15rem .2rem; background:linear-gradient(90deg,rgba(23,46,58,.38),transparent);}
[data-testid="stTabs"] [data-baseweb="tab"] {height:3.2rem; padding:0 1.2rem; border:1px solid rgba(157,198,204,.12); border-radius:13px 13px 0 0; color:#c1d0d4; background:linear-gradient(145deg,rgba(24,43,56,.76),rgba(16,29,42,.56)); transition:background .22s ease, border-color .22s ease, color .22s ease, transform .22s ease; backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {background:rgba(49,88,99,.82); color:#fff; border-color:#5f8b96;}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {background:linear-gradient(145deg,#1c5860,#16404c); color:#fff; border-color:#73d8c0; box-shadow:0 -2px 16px rgba(86,218,188,.18), inset 0 0 0 1px rgba(255,255,255,.07); font-weight:750;}
[data-baseweb="popover"] {z-index:10000!important; animation: menu-appear .18s ease-out both;}
[data-baseweb="popover"] > div, [data-baseweb="menu"] {background:rgba(17,31,44,.94)!important; border:1px solid rgba(157,198,204,.48)!important; border-radius:14px!important; box-shadow:0 18px 44px rgba(0,0,0,.42), inset 0 1px rgba(255,255,255,.08)!important; backdrop-filter:blur(16px) saturate(130%); -webkit-backdrop-filter:blur(16px) saturate(130%); overflow:hidden;}
[role="listbox"] {background:rgba(17,31,44,.96)!important; border:1px solid rgba(157,198,204,.48)!important; border-radius:14px!important; box-shadow:0 18px 44px rgba(0,0,0,.42)!important; backdrop-filter:blur(16px) saturate(130%); -webkit-backdrop-filter:blur(16px) saturate(130%);}
[role="option"] {background:transparent!important; color:#edf6f7!important; transition:background .16s ease, padding .16s ease;}
[role="option"]:hover, [role="option"][aria-selected="true"] {background:rgba(44,103,112,.72)!important; color:#fff!important;}
[data-baseweb="select"] > div {background:linear-gradient(120deg,rgba(31,53,66,.92),rgba(23,38,52,.9))!important; border:1px solid rgba(127,169,178,.6)!important; border-radius:12px!important; box-shadow:inset 0 1px rgba(255,255,255,.06); transition:border-color .2s ease,box-shadow .2s ease,background .2s ease;}
[data-baseweb="select"]:hover > div {border-color:rgba(124,216,198,.82)!important;}
[data-baseweb="select"]:focus-within > div {border-color:#78dfc6!important; box-shadow:0 0 0 3px rgba(120,223,198,.2),0 8px 24px rgba(0,0,0,.14);}
[data-testid="stSpinner"] {display:inline-flex; align-items:center; width:max-content; max-width:100%; padding:.55rem .8rem; border:1px solid rgba(143,190,198,.3); border-radius:12px; background:linear-gradient(120deg,rgba(24,54,67,.82),rgba(21,38,54,.78))!important; box-shadow:0 8px 24px rgba(0,0,0,.16),inset 0 1px rgba(255,255,255,.07); backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px); color:#e8f3f4;}
[data-testid="stSpinner"] > div, .stSpinner > div {background:transparent!important;}
[data-testid="stSpinner"] p, .stSpinner p, [data-testid="stStatusWidget"] p {color:#e8f3f4!important;}
[data-testid="stStatusWidget"] {background:rgba(22,43,57,.82)!important; border:1px solid rgba(143,190,198,.28)!important; border-radius:12px!important; box-shadow:0 8px 24px rgba(0,0,0,.16)!important; backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);}
[data-testid="stMetric"] {background:linear-gradient(145deg,rgba(28,51,65,.72),rgba(19,35,48,.66)); border:1px solid rgba(126,166,176,.28); border-radius:16px; padding:1rem 1.1rem; box-shadow:inset 0 1px rgba(255,255,255,.06); backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);}
[data-testid="stMetricValue"] {color:#f3f8f9;}
[data-testid="stExpander"] {border:1px solid rgba(126,166,176,.3); border-radius:14px; background:rgba(20,37,51,.4); transition:border-color .2s ease, background .2s ease;}
[data-testid="stExpander"]:hover {border-color:rgba(126,205,190,.55); background:rgba(26,49,62,.52);}
div.stButton > button[kind="primary"] {background:linear-gradient(100deg,#1a9d86,#65c9ad); color:#071b1a; border:0; font-weight:800; transition:transform .18s ease, box-shadow .18s ease;}
div.stButton > button[kind="primary"]:hover {transform:translateY(-1px); box-shadow:0 7px 22px rgba(38,190,158,.23);}
.road-safety-card {display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.9rem 1.1rem; margin:.75rem 0 1rem; border:1px solid rgba(255,255,255,.16); border-radius:16px; background:linear-gradient(110deg,rgba(27,48,62,.74),rgba(20,35,50,.64)); box-shadow:0 12px 32px rgba(0,0,0,.18),inset 0 1px rgba(255,255,255,.08); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);}
.road-safety-title {font-weight:750; color:#f2f7f8; font-size:1.02rem;}
.road-safety-note {color:#b9cbd0; font-size:.86rem; margin-top:.18rem;}
.road-safety-badge {min-width:104px; text-align:center; padding:.55rem .9rem; border-radius:12px; color:#fff; font-weight:850; letter-spacing:.04em; text-transform:uppercase; animation:safety-pulse 2.4s ease-in-out infinite; box-shadow:0 0 18px currentColor;}
.road-safety-safe {background:linear-gradient(135deg,#1972bb,#3399ec); color:#d8efff;}
.road-safety-caution {background:linear-gradient(135deg,#ba7912,#edb631); color:#fff0bf;}
.road-safety-risky {background:linear-gradient(135deg,#ad3038,#e44e55); color:#ffe1e3;}
.road-description-header {display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.75rem 1rem; margin:.8rem 0 .65rem; border:1px solid rgba(137,185,192,.38); border-radius:16px; background:linear-gradient(120deg,rgba(26,58,70,.86),rgba(18,36,52,.82)); box-shadow:0 10px 28px rgba(0,0,0,.19),inset 0 1px rgba(255,255,255,.1); backdrop-filter:blur(16px) saturate(130%); -webkit-backdrop-filter:blur(16px) saturate(130%);}
.road-description-heading {font-size:.8rem; font-weight:850; letter-spacing:.12em; text-transform:uppercase; color:#9ce5d3;}
.road-description-details {padding:.85rem 1rem; margin:0 0 1rem; border:1px solid rgba(137,185,192,.24); border-radius:14px; background:linear-gradient(120deg,rgba(24,43,57,.62),rgba(17,31,45,.58)); box-shadow:inset 0 1px rgba(255,255,255,.06);}
@keyframes menu-appear {from {opacity:0; transform:translateY(-4px) scale(.99);} to {opacity:1; transform:translateY(0) scale(1);}}
@keyframes safety-pulse {0%,100% {filter:brightness(1); box-shadow:0 0 10px currentColor;} 50% {filter:brightness(1.13); box-shadow:0 0 21px currentColor;}}
@media (prefers-reduced-motion: reduce) {*,*::before,*::after {animation-duration:.01ms!important; animation-iteration-count:1!important; scroll-behavior:auto!important; transition-duration:.01ms!important;}}
</style>
<div class="road-hero">
  <div class="road-kicker">ROAD SIGNAL · CRASH PATTERNS → SAFER STREETS</div>
  <div class="road-title">Road safety maps</div>
  <p class="road-subtitle">Explore the included street heatmap, investigate its busiest crash zone, or build a view from your own location data.</p>
</div>
""", unsafe_allow_html=True)

selected_view = st.segmented_control("Map view", ["Street heatmap", "Hotspot review", "Generate a map"], default="Street heatmap", key="app_view")

if selected_view == "Street heatmap":
    st.subheader("Toronto, Canada — street and intersection crash history")
    st.caption("The included records contain road names and coordinates. Search for a road, choose a crash type, or narrow the year range.")
    if not TORONTO_FILE.exists():
        st.error("The included Toronto map file is missing from the project's data folder.")
    else:
        road_data, data_counts = load_toronto(str(TORONTO_FILE), TORONTO_FILE.stat().st_mtime)
        min_date, max_date = road_data["date"].min(), road_data["date"].max()
        st.caption(f"{data_counts['crashes']:,} mapped crash events • {min_date:%Y}–{max_date:%Y} • repeated collision IDs counted once")
        if pd.notna(min_date) and pd.notna(max_date) and min_date.year < max_date.year:
            years = st.slider("Years to show", int(min_date.year), int(max_date.year), (int(min_date.year), int(max_date.year)), key="toronto_years")
            road_data = road_data[road_data["date"].isna() | road_data["date"].dt.year.between(*years)]
        type_choices = ["All crash types"] + sorted(value for value in road_data["crash_type"].dropna().unique().tolist() if str(value).strip())
        chosen_type = st.selectbox("Crash type", type_choices, key="toronto_type")
        if chosen_type != "All crash types":
            road_data = road_data[road_data["crash_type"] == chosen_type]
        comparison_data = road_data.copy()
        road_choices = ["All roads and intersections"] + sorted(road_data["road"].dropna().unique().tolist())
        chosen_road = st.selectbox("Find a road or intersection", road_choices, key="toronto_road")
        if chosen_road != "All roads and intersections":
            road_data = road_data[road_data["road"] == chosen_road]
        st.session_state["toronto_hotspot_records"] = road_data
        points = st.checkbox("Show crash locations on the heatmap", value=True)
        if road_data.empty:
            st.info("No records match these choices. Widen the year range or choose another road or crash type.")
        heat = pdk.Layer("HeatmapLayer", data=road_data, get_position="[longitude, latitude]", get_weight=1, radius_pixels=42, intensity=1.15, threshold=0.035)
        layers = [heat]
        densest_zone = cached_hotspot(road_data, radius_m=150)
        if points:
            layers.append(pdk.Layer("ScatterplotLayer", data=road_data, get_position="[longitude, latitude]", get_radius=32, get_fill_color=[26, 75, 160, 150], pickable=True))
        if densest_zone:
            layers.append(pdk.Layer(
                "ScatterplotLayer",
                data=[{"longitude": densest_zone["longitude"], "latitude": densest_zone["latitude"]}],
                get_position="[longitude, latitude]", get_radius=150, radius_units="meters",
                radius_min_pixels=5, radius_max_pixels=36, stroked=True, filled=False,
                get_line_color=[18, 128, 111, 240], line_width_min_pixels=3,
            ))
        if chosen_road != "All roads and intersections":
            center = [float(road_data["longitude"].median()), float(road_data["latitude"].median())]
            zoom = 13
        else:
            center = [-79.38, 43.72]
            zoom = TORONTO_BASE_ZOOM
        deck = pdk.Deck(
            layers=layers,
            views=[bounded_map_view(TORONTO_VIEW_BOUNDS)],
            initial_view_state=pdk.ViewState(
                latitude=center[1], longitude=center[0], zoom=zoom,
                min_zoom=TORONTO_BASE_ZOOM, max_zoom=17,
            ),
            tooltip={"text": "{road}\nCrash type: {crash_type}"}, map_style="light",
        )
        st.pydeck_chart(deck, width="stretch", height=560)
        if not comparison_data.empty:
            road_counts = comparison_data.groupby("road").size().sort_values()
            description_road = chosen_road if chosen_road != "All roads and intersections" else str(road_counts.idxmax())
            description_rows = road_data if chosen_road != "All roads and intersections" else comparison_data[comparison_data["road"] == description_road]
            selected_count = int(description_rows.shape[0])
            percentile = float(road_counts.rank(pct=True, method="average").get(description_road, 0.5))
            if percentile <= 1 / 3:
                status, style = "Fewer records", "safe"
            elif percentile <= 2 / 3:
                status, style = "Moderate", "caution"
            else:
                status, style = "Most records", "risky"
            most_common = description_rows["crash_type"].mode()
            common_text = str(most_common.iloc[0]) if not most_common.empty else "type not recorded"
            road_label = escape(description_road)
            common_label = escape(common_text)
            description_label = "Selected road" if chosen_road != "All roads and intersections" else "Most recorded road · choose a road above to change"
            st.markdown(
                f'<div class="road-description-header"><div class="road-description-heading">Road description · {description_label}</div>'
                f'<div class="road-safety-badge road-safety-{style}">{status}</div></div>'
                f'<div class="road-description-details"><div class="road-safety-title">{road_label}</div>'
                f'<div class="road-safety-note">{selected_count:,} recorded incidents · Most common crash type: {common_label}</div>'
                f'<div class="road-safety-note">Relative ranking by recorded counts among roads under the current filters; it is not a safety rating and does not account for traffic volume.</div></div>',
                unsafe_allow_html=True,
            )
        if densest_zone:
            st.caption(f"Highest-count zone highlighted · {densest_zone['crashes']:,} records within 150 m. Open Hotspot review for a breakdown and nearby street photos.")
        roads = road_data.groupby("road").agg(**{"Recorded crashes": ("road", "size"), "Most common type": ("crash_type", lambda x: x.mode().iloc[0] if not x.mode().empty else "")}).sort_values("Recorded crashes", ascending=False).head(25).reset_index().rename(columns={"road": "Road / intersection"})
        st.subheader("Roads with the most records")
        st.dataframe(roads, width="stretch", hide_index=True)
        st.caption("These historical counts are not adjusted for traffic volume, so they are not a crash chance per journey.")

elif selected_view == "Generate a map":
    st.subheader("Create a map or data view")
    st.write("Add a CSV or Excel file. Coordinates and street names are optional. The generator creates a geographic heatmap when coordinates are available and otherwise summarizes the columns you provide.")
    uploaded = st.file_uploader("Choose a data file", type=["csv", "xlsx"], key="generated_map_upload")
    if uploaded is not None:
        try:
            st.session_state.pop("uploaded_hotspot_source", None)
            frame = read_crash_file(uploaded, uploaded.name)
            if looks_like_data_dictionary(frame, uploaded.name):
                st.warning("This file is a data dictionary: it describes the dataset's fields but does not contain crash records or coordinates, so it cannot produce a crash map.")
                st.caption("Upload the actual crash records CSV (the file named h9gi-nx95.csv), not MVCollisionsDataDictionary_20190813_ERD.csv.")
                st.link_button("Open the NYC crash records download page", "https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95/data")
            elif frame.empty or len(frame.columns) == 0:
                st.warning("This file has no data rows to visualize.")
            else:
                st.caption(f"{len(frame):,} rows · {len(frame.columns):,} columns")
                points, coordinate_info = coordinate_records(frame)
                if points is not None and not points.empty:
                    if len(points) > 50_000:
                        st.warning(
                            f"{len(points):,} rows have valid coordinates. To keep the map responsive, a reproducible sample of 50,000 points is shown."
                        )
                        points = points.sample(n=50_000, random_state=26001).sort_index()
                    st.markdown("**Geographic heatmap** · plotted from the latitude and longitude values in your file.")
                    if coordinate_info["valid"] < len(frame):
                        st.caption(f"Showing {coordinate_info['valid']:,} rows with valid coordinates; {len(frame) - coordinate_info['valid']:,} rows have missing or invalid coordinates.")

                    map_points = points.copy()
                    road_fields = upload_column_candidates(frame, "road")
                    if not road_fields and coordinate_info.get("label"):
                        road_fields = [coordinate_info["label"]]
                    road_column = road_fields[0] if road_fields else None
                    if road_fields:
                        map_points["road"] = frame.loc[map_points["_source_index"], road_column].fillna("").astype(str).str.strip().to_numpy()
                    else:
                        st.caption("This file has no road or location name column. The map can still be explored by crash category.")

                    type_fields = upload_column_candidates(frame, "crash_type")
                    if type_fields:
                        type_column = type_fields[0]
                        map_points["crash_type"] = frame.loc[map_points["_source_index"], type_column].fillna("").astype(str).str.strip().to_numpy()
                        type_options, _ = uploaded_choices(map_points["crash_type"], limit=300)
                        chosen_upload_type = st.selectbox(
                            "Filter by crash category",
                            ["All categories"] + type_options,
                            key=f"generated_type_value_{uploaded.name}",
                        )
                        if chosen_upload_type != "All categories":
                            map_points = map_points[map_points["crash_type"] == chosen_upload_type].copy()
                    else:
                        chosen_upload_type = "All categories"
                        st.caption("No clear crash category column was detected; all mapped records are included.")

                    comparison_points = map_points.copy()
                    chosen_upload_road = "All roads or locations"
                    if road_column:
                        road_options, _ = uploaded_choices(map_points["road"], limit=None)
                        chosen_upload_road = st.selectbox(
                            "Select or search a road or location",
                            ["All roads or locations"] + road_options,
                            help="Open the list and type to search all road or location names in the uploaded file.",
                            key=f"generated_road_value_{uploaded.name}",
                        )
                        if chosen_upload_road != "All roads or locations":
                            map_points = map_points[map_points["road"] == chosen_upload_road].copy()

                    if road_column:
                        map_points["label"] = map_points["road"].where(map_points["road"].str.strip().ne(""), map_points["label"])
                    st.session_state["uploaded_hotspot_source"] = {
                        "name": uploaded.name,
                        "frame": frame,
                        "points": points,
                    }

                    heat = pdk.Layer("HeatmapLayer", data=map_points, get_position="[longitude, latitude]", get_weight=1, radius_pixels=42, intensity=1.15, threshold=0.035)
                    point_layer = pdk.Layer("ScatterplotLayer", data=map_points, get_position="[longitude, latitude]", get_radius=30, get_fill_color=[26, 75, 160, 150], pickable=True)
                    densest_zone = cached_hotspot(map_points, radius_m=150)
                    layers = [heat, point_layer]
                    if densest_zone:
                        layers.append(pdk.Layer(
                            "ScatterplotLayer",
                            data=[{"longitude": densest_zone["longitude"], "latitude": densest_zone["latitude"]}],
                            get_position="[longitude, latitude]", get_radius=150, radius_units="meters",
                            radius_min_pixels=5, radius_max_pixels=36, stroked=True, filled=False,
                            get_line_color=[18, 128, 111, 240], line_width_min_pixels=3,
                        ))
                    if map_points.empty:
                        st.info("No records match the selected road and category. Clear a filter to show more locations.")
                        center = [float(points["longitude"].median()), float(points["latitude"].median())]
                    else:
                        center = [float(map_points["longitude"].median()), float(map_points["latitude"].median())]
                    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=center[1], longitude=center[0], zoom=10), tooltip={"text": "{label}"}, map_style="light")
                    st.pydeck_chart(deck, width="stretch", height=540)
                    if road_column and not comparison_points.empty:
                        upload_road_counts = comparison_points.groupby("road").size().sort_values()
                        description_road = chosen_upload_road if chosen_upload_road != "All roads or locations" else str(upload_road_counts.idxmax())
                        description_rows = map_points if chosen_upload_road != "All roads or locations" else comparison_points[comparison_points["road"] == description_road]
                        selected_count = int(description_rows.shape[0])
                        road_percentile = float(upload_road_counts.rank(pct=True, method="average").get(description_road, 0.5))
                        if road_percentile <= 1 / 3:
                            upload_status, upload_style = "Fewer records", "safe"
                        elif road_percentile <= 2 / 3:
                            upload_status, upload_style = "Moderate", "caution"
                        else:
                            upload_status, upload_style = "Most records", "risky"
                        upload_patterns = description_rows["crash_type"].mode() if "crash_type" in description_rows else pd.Series(dtype="object")
                        upload_common = str(upload_patterns.iloc[0]) if not upload_patterns.empty and upload_patterns.iloc[0].strip() else "type not recorded"
                        upload_road_label = escape(description_road)
                        upload_common_label = escape(upload_common)
                        upload_description_label = "Selected road" if chosen_upload_road != "All roads or locations" else "Most recorded road · choose a road above to change"
                        st.markdown(
                            f'<div class="road-description-header"><div class="road-description-heading">Road description · {upload_description_label}</div>'
                            f'<div class="road-safety-badge road-safety-{upload_style}">{upload_status}</div></div>'
                            f'<div class="road-description-details"><div class="road-safety-title">{upload_road_label}</div>'
                            f'<div class="road-safety-note">{selected_count:,} mapped incidents · Most common crash type: {upload_common_label}</div>'
                            f'<div class="road-safety-note">Relative ranking by recorded counts among locations under the current filters; it is not a safety rating and does not account for traffic volume.</div></div>',
                            unsafe_allow_html=True,
                        )
                    elif not map_points.empty:
                        st.caption("Select a road description when the uploaded file includes a road or location name column.")
                    if densest_zone:
                        st.caption(f"Highest-count zone highlighted · {densest_zone['crashes']:,} records within 150 m. Open Hotspot review for a breakdown and nearby street photos.")
                else:
                    st.session_state.pop("uploaded_hotspot_source", None)
                    st.markdown("**Data pattern view** · this file has no usable coordinates, so the chart summarizes its values without assigning invented map locations.")
                    categories = categorical_columns(frame)
                    numeric = numeric_columns(frame)
                    if categories:
                        group_column = st.selectbox("Group records by", categories, key="generated_group_column")
                        measures = ["Record count"] + numeric
                        measure = st.selectbox("Measure", measures, key="generated_pattern_measure")
                        working = frame.loc[frame[group_column].notna()].copy()
                        if measure == "Record count":
                            grouped = working.groupby(group_column).size().sort_values(ascending=False).head(30)
                            value_name = "Records"
                        else:
                            working[measure] = pd.to_numeric(working[measure], errors="coerce")
                            grouped = working.groupby(group_column)[measure].sum(min_count=1).dropna().sort_values(ascending=False).head(30)
                            value_name = f"Total {measure}"
                        if not grouped.empty:
                            labels = [str(value)[:60] for value in grouped.index]
                            height = max(3.2, min(9, 0.32 * len(grouped) + 1.5))
                            fig, ax = plt.subplots(figsize=(10, height))
                            ax.barh(labels[::-1], grouped.to_numpy()[::-1], color="#d95f4b")
                            ax.set_xlabel(value_name)
                            ax.set_ylabel(str(group_column)[:60])
                            ax.grid(axis="x", alpha=0.22)
                            fig.tight_layout()
                            st.pyplot(fig, clear_figure=True)
                            plt.close(fig)
                            table = grouped.rename(value_name).rename_axis("Category").reset_index()
                            table["Category"] = table["Category"].astype(str)
                            st.dataframe(table, width="stretch", hide_index=True)
                        else:
                            st.info("There are no populated values to summarize in that column.")
                    elif numeric:
                        number_column = st.selectbox("Numeric column", numeric, key="generated_numeric_column")
                        values = pd.to_numeric(frame[number_column], errors="coerce").dropna()
                        if not values.empty:
                            bins = pd.cut(values, bins=min(20, max(1, values.nunique()))).value_counts(sort=False)
                            labels = [str(interval) for interval in bins.index]
                            fig, ax = plt.subplots(figsize=(10, 4.5))
                            ax.bar(range(len(bins)), bins.to_numpy(), color="#d95f4b")
                            ax.set_xticks(range(len(bins)), labels, rotation=45, ha="right")
                            ax.set_xlabel(str(number_column)[:60])
                            ax.set_ylabel("Records")
                            ax.grid(axis="y", alpha=0.22)
                            fig.tight_layout()
                            st.pyplot(fig, clear_figure=True)
                            plt.close(fig)
                        else:
                            st.info("That numeric column has no usable values.")
                    else:
                        st.info("The file has rows, but no populated values that can be grouped into a chart.")
                with st.expander("Preview uploaded rows"):
                    st.dataframe(frame.head(100), width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"This file could not be loaded or visualized: {exc}")

elif selected_view == "Hotspot review":
    st.subheader("Investigate the highest-count zone")
    st.write("The app finds the circle with the most recorded crash points within your chosen distance. It describes patterns in those records; the count alone cannot prove why crashes happened or measure per-trip risk.")

    toronto_hotspot_records = st.session_state.get("toronto_hotspot_records")
    if toronto_hotspot_records is None and TORONTO_FILE.exists():
        toronto_hotspot_records, _ = load_toronto(str(TORONTO_FILE), TORONTO_FILE.stat().st_mtime)
    source_options = {"Toronto crash map": toronto_hotspot_records}
    uploaded_source = st.session_state.get("uploaded_hotspot_source")
    if uploaded_source:
        source_options[f"Uploaded file · {uploaded_source['name']}"] = uploaded_source
    active_sources = [name for name, value in source_options.items() if value is not None]
    if not active_sources:
        st.info("Load the Toronto map data or upload a file with latitude and longitude values to start a hotspot review.")
    else:
        selected_source = st.selectbox("Dataset", active_sources, key="hotspot_source_choice")
        search_radius = st.slider("Hotspot search distance", 75, 500, 150, step=25, format="%d m", key="hotspot_radius")
        source = source_options[selected_source]
        if isinstance(source, dict):
            uploaded_frame = source["frame"]
            coordinates = source["points"]
            full_event_rows = uploaded_frame.loc[coordinates["_source_index"].tolist()]
            hotspot = cached_hotspot(coordinates, search_radius)
            if hotspot:
                index_values = hotspot["records"]["_source_index"].tolist()
                event_rows = uploaded_frame.loc[index_values]
            else:
                event_rows = pd.DataFrame()
        else:
            uploaded_frame = None
            full_event_rows = source
            hotspot = cached_hotspot(source, search_radius)
            event_rows = hotspot["records"] if hotspot else pd.DataFrame()

        if not hotspot:
            st.warning("There are no valid coordinate records to review in this selection.")
        else:
            share = 100 * hotspot["crashes"] / max(1, hotspot["valid_records"])
            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("Records in busiest zone", f"{hotspot['crashes']:,}")
            metric_b.metric("Share of mapped records", f"{share:.1f}%")
            metric_c.metric("Search distance", f"{hotspot['radius_m']} m")
            st.caption(f"Center: {hotspot['latitude']:.5f}, {hotspot['longitude']:.5f} · This identifies the densest recorded area, not a statistically adjusted crash risk.")

            road_field = find_field(full_event_rows, (
                "roadname", "streetname", "onstreetname", "primaryroad", "road", "street",
                "intersection", "crossstreet", "address", "location",
            ))
            pattern_field = find_field(full_event_rows, (
                "crashtype", "collisiontype", "accidenttype", "injurytype", "severity",
                "accidentclass", "acclass", "impacttype", "contributingfactorvehicle1",
                "contributingfactor", "cause", "factor",
            ))
            time_field = find_field(full_event_rows, (
                "year", "crashdate", "collisiondate", "accdate", "date", "datetime", "time",
            ))

            road_values = usable_values(full_event_rows[road_field]) if road_field else []
            pattern_values = usable_values(full_event_rows[pattern_field]) if pattern_field else []
            available_years = []
            if time_field:
                available_years = sorted(
                    values_as_years(full_event_rows[time_field], time_field).dropna().unique().tolist(),
                    key=lambda value: int(value),
                )

            filter_a, filter_b, filter_c = st.columns(3)
            road_filter, pattern_filter, year_filter = "All locations", "All patterns", "All years"
            with filter_a:
                if road_field and road_values:
                    road_filter = st.selectbox("Road or location", ["All locations"] + road_values, key="hotspot_road_value")
                else:
                    st.caption("Road names are not available in this file.")
            with filter_b:
                if pattern_field and pattern_values:
                    pattern_filter = st.selectbox("Crash category or recorded factor", ["All patterns"] + pattern_values, key="hotspot_pattern_value")
                else:
                    st.caption("Crash type details are not available in this file.")
            with filter_c:
                if time_field and available_years:
                    year_filter = st.selectbox("Year", ["All years"] + available_years, key="hotspot_year_value")
                else:
                    st.caption("Dates or years are not available in this file.")

            analysis_rows = event_rows.copy()
            if road_field and road_filter != "All locations":
                analysis_rows = analysis_rows.loc[analysis_rows[road_field].astype(str).str.strip() == road_filter]
            if pattern_field and pattern_filter != "All patterns":
                analysis_rows = analysis_rows.loc[analysis_rows[pattern_field].astype(str).str.strip() == pattern_filter]
            if time_field and year_filter != "All years":
                event_years = values_as_years(analysis_rows[time_field], time_field)
                analysis_rows = analysis_rows.loc[(event_years == year_filter).fillna(False)]

            st.caption(f"Showing {len(analysis_rows):,} of {hotspot['crashes']:,} records in this hotspot with the selected filters.")
            road_counts = top_counts(analysis_rows[road_field]) if road_field else {}
            category_counts = top_counts(analysis_rows[pattern_field]) if pattern_field else {}
            year_counts = {}
            if time_field:
                years = values_as_years(analysis_rows[time_field], time_field).dropna()
                year_counts = {str(year): int(count) for year, count in years.value_counts().sort_index().items()}
            if road_counts:
                st.markdown("**Most common roads or locations in this zone**")
                st.dataframe(pd.DataFrame({"Road / location": list(road_counts), "Records": list(road_counts.values())}), width="stretch", hide_index=True)
            if category_counts:
                st.markdown("**Most common recorded crash patterns**")
                st.dataframe(pd.DataFrame({"Recorded category": list(category_counts), "Records": list(category_counts.values())}), width="stretch", hide_index=True)
            if year_counts:
                st.markdown("**Records by year**")
                st.dataframe(pd.DataFrame({"Year": list(year_counts), "Records": list(year_counts.values())}), width="stretch", hide_index=True)

            st.divider()
            st.markdown("### What the records show")
            st.write(f"The busiest {search_radius}-metre zone contains **{hotspot['crashes']:,} of {hotspot['valid_records']:,}** mapped records ({share:.1f}%).")
            if road_counts:
                leading_road, leading_road_count = next(iter(road_counts.items()))
                st.write(f"The most common road or location label is **{leading_road}** ({leading_road_count:,} records in this zone).")
            if category_counts:
                leading_value, leading_count = next(iter(category_counts.items()))
                zone_values = event_rows[pattern_field].dropna().astype(str).str.strip()
                zone_values = zone_values[zone_values.ne("") & ~zone_values.str.casefold().isin(("nan", "none", "unknown", "n/a"))]
                outside_rows = full_event_rows.drop(index=event_rows.index, errors="ignore")
                outside_values = outside_rows[pattern_field].dropna().astype(str).str.strip()
                outside_values = outside_values[~outside_values.str.casefold().isin((
                    "nan", "none", "unknown", "n/a", "na", "null", "not available",
                    "not recorded", "unspecified",
                ))]
                zone_share = 100 * leading_count / max(1, len(zone_values))
                if outside_values.empty:
                    st.write(f"The most frequent recorded pattern is **{leading_value}** ({leading_count:,} records in this zone; {zone_share:.1f}% of records with a value). No records outside this zone are available for comparison.")
                else:
                    outside_share = 100 * int(outside_values.eq(leading_value).sum()) / len(outside_values)
                    st.write(f"The most frequent recorded pattern is **{leading_value}** ({leading_count:,} records in this zone; {zone_share:.1f}% of records with a value). It appears in {outside_share:.1f}% of records outside this zone.")
            else:
                st.write("There are no recorded crash-pattern details to summarize for these filters.")
            if year_counts:
                leading_year = max(year_counts, key=year_counts.get)
                st.write(f"The busiest recorded year in this zone is **{leading_year}** ({year_counts[leading_year]:,} records).")
            st.caption("Crash counts are not adjusted for traffic volume or road length.")

            st.divider()
            st.markdown("### Nearby street images")
            st.write("Find public street photos near this hotspot, then choose one to preview or scan.")
            photo_search_key = f"{hotspot['latitude']:.6f}:{hotspot['longitude']:.6f}:500"
            if st.button("Find nearby photos", key=f"find_photos_{photo_search_key}"):
                st.session_state["kartaview_photo_search_key"] = photo_search_key
            photos = []
            search_done = st.session_state.get("kartaview_photo_search_key") == photo_search_key
            if search_done:
                try:
                    photos = cached_kartaview_photos(hotspot["latitude"], hotspot["longitude"], 500)
                except NoOpenablePhotosError:
                    photos = []
                except Exception:
                    st.info("Nearby street photos are temporarily unavailable. The crash-data review remains above.")
            if photos:
                photo_index = st.selectbox(
                    "Nearby photo",
                    range(len(photos)),
                    format_func=lambda index: (
                        f"{photos[index]['distance_m']} m away"
                        + (f" · {photos[index]['captured']}" if photos[index]["captured"] else "")
                    ),
                    key=f"hotspot_photo_{hotspot['latitude']:.3f}_{hotspot['longitude']:.3f}",
                )
                photo = photos[photo_index]
                image_bytes = None
                image_type = None
                try:
                    photo, image_bytes, image_type = cached_kartaview_image(photo)
                except Exception:
                    st.info("This photo could not be opened. The crash-data review remains available above.")
                time_record = dominant_time_window(analysis_rows)
                weather_record = dominant_record_value(analysis_rows, (
                    "weathercondition", "weather", "atmosphericcondition", "roadweather",
                ))
                lighting_record = dominant_record_value(analysis_rows, (
                    "lightingcondition", "lightcondition", "lightconditions", "lighting", "light",
                ))
                leading_pattern = next(iter(category_counts.items()), None)
                focus = focus_from_patterns(category_counts.keys())
                road_name = next(iter(road_counts), f"Near {hotspot['latitude']:.5f}, {hotspot['longitude']:.5f}")
                time_text = f"{time_record['value']} ({time_record['count']:,})" if time_record else "time window not recorded"
                weather_text = f"{weather_record['value']} ({weather_record['count']:,})" if weather_record else "not recorded"
                lighting_text = f"{lighting_record['value']} ({lighting_record['count']:,})" if lighting_record else "not recorded"
                snapshot_text = (
                    f"RECORD SNAPSHOT: {len(analysis_rows):,} past incidents; most often {time_text}; "
                    f"mostly {weather_text} weather and {lighting_text} lighting."
                )
                context = {
                    "road": road_name,
                    "focus": focus,
                    "snapshot": snapshot_text,
                    "patterns": list(category_counts)[:4],
                    "patternEvidence": (
                        f"Yes, {leading_pattern[0]} appears in {leading_pattern[1]:,} records"
                        if leading_pattern else ""
                    ),
                    "weather": weather_record["value"] if weather_record else "",
                    "lighting": lighting_record["value"] if lighting_record else "",
                    "captured": photo.get("captured", ""),
                    "imageUrls": photo["image_urls"],
                }
                context["captured"] = photo.get("captured", context["captured"])
                context["imageUrls"] = photo["image_urls"]

                if image_bytes:
                    with st.container(border=True):
                        st.markdown("**Photo preview**")
                        st.image(image_bytes, caption=f"KartaView photo · {photo['distance_m']} m away")
                    with st.container(border=True):
                        st.markdown("**Street-safety scan**")
                        st.caption("The first scan downloads about 250 MB of model files to your browser.")
                        if st.button("Run street-safety scan", key=f"scan_photo_{photo.get('id', photo_index)}"):
                            st.iframe(
                                image_review_html(context, image_bytes, image_type),
                                height=1450, width="stretch", alt="Hotspot street-safety scan based on a KartaView photo",
                            )
                st.link_button("Open this location in KartaView", photo["source_url"])
                st.caption("© Grab and KartaView Contributors · CC BY-SA 4.0. Photos may be older than the crash records.")
            elif search_done:
                st.info("No nearby KartaView photos could be opened for this hotspot. The crash-record review remains available above.")
            else:
                st.caption("Choose Find nearby photos to search for available street imagery.")

            uploaded_photo = st.file_uploader(
                "Upload a photo of this spot",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"hotspot_uploaded_photo_{photo_search_key}",
            )
            if uploaded_photo is not None:
                uploaded_bytes = uploaded_photo.getvalue()
                uploaded_type = uploaded_photo.type or "image/jpeg"
                st.image(uploaded_bytes, caption="Your photo")
                st.caption("Your photo is used only for this review, is not saved, and is not sent to an AI service. The scan runs in your browser.")
                st.caption("The first scan downloads about 250 MB of model files to your browser.")
                if st.button("Run street-safety scan", key=f"scan_uploaded_{photo_search_key}"):
                    leading_pattern = next(iter(category_counts.items()), None)
                    local_context = {
                        "road": next(iter(road_counts), f"Near {hotspot['latitude']:.5f}, {hotspot['longitude']:.5f}"),
                        "focus": focus_from_patterns(category_counts.keys()),
                        "snapshot": f"RECORD SNAPSHOT: {len(analysis_rows):,} past incidents in this hotspot.",
                        "patterns": list(category_counts)[:4],
                        "patternEvidence": (
                            f"Yes, {leading_pattern[0]} appears in {leading_pattern[1]:,} records"
                            if leading_pattern else ""
                        ),
                        "imageUrls": [],
                    }
                    st.iframe(
                        image_review_html(local_context, uploaded_bytes, uploaded_type),
                        height=1450, width="stretch", alt="Street-safety scan based on your uploaded photo",
                    )
with st.expander("Sources and notes"):
    st.markdown("""
Toronto data comes from the [City of Toronto Open Data Portal](https://open.toronto.ca/dataset/motor-vehicle-collisions-involving-killed-or-seriously-injured-persons/).

Maps summarize historical reports in their source coverage. They do not forecast individual crashes. Uploaded data is plotted geographically only when usable coordinates are present.
""")
