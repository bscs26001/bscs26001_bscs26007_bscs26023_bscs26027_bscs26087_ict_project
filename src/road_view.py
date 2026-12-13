"""Normalize common geolocated crash CSVs for the road history screen."""
import re
from io import BytesIO

import pandas as pd


ALIASES = {
    "latitude": ("latitude", "lat", "wgs84latcoord", "latitude_wgs84"),
    "longitude": ("longitude", "lon", "lng", "wgs84loncoord", "longitude_wgs84"),
    "street1": ("street1", "stname1", "road", "roadname", "street", "location", "roadlocation", "roadlocation1", "primaryroad", "onstreetname", "streetname", "addressroadprimary"),
    "street2": ("street2", "stname2", "intersectingroad", "crossstreet", "roadlocation2", "offstreetname"),
    "crash_type": ("impacttype", "impactype", "collisiontype", "collisionconfiguration", "accidenttype", "crashtype", "injurytype", "severity", "contributingfactorvehicle1"),
    "serious": ("severity", "accidentclass", "acclass", "injuryseverity", "fatalities", "numberofpersonskilled"),
    "crash_id": ("accnum", "collisionid", "crashid", "casenumber", "casefilenumber", "eventid"),
    "area": ("city", "municipality", "district", "region", "country", "wardname", "neighbourhood", "borough"),
    "date": ("date", "accdate", "collisiondate", "crashdate", "datetime", "accidentdatetime"),
}


def _norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _find(columns, key):
    normalized = {_norm(column): column for column in columns}
    for alias in ALIASES[key]:
        if alias in normalized:
            return normalized[alias]
    return None


def _text(value, fallback):
    if pd.isna(value) or not str(value).strip():
        return fallback
    return str(value).strip()


def _clean_crash_type(value):
    text = _text(value, "")
    return re.sub(r"\s*\(internal code\)\s*", " ", text, flags=re.IGNORECASE).strip()


def read_crash_file(file, filename=None):
    """Read CSVs with common Windows encodings and correctly detect renamed XLSX files."""
    name = (filename or getattr(file, "name", "")).casefold()
    content = file if isinstance(file, bytes) else file.read()
    if hasattr(file, "seek"):
        file.seek(0)
    # XLSX workbooks are ZIP containers and begin with this signature. This also
    # handles a workbook that was accidentally given a .csv filename.
    if content.startswith(b"PK\x03\x04") or name.endswith(".xlsx"):
        return pd.read_excel(BytesIO(content))
    errors = []
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(BytesIO(content), encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError("Could not read the CSV text encoding. Save it as CSV UTF-8 in Excel and try again. " + "; ".join(errors))


def prepare_geolocated_crashes(frame, dataset_name="Uploaded dataset"):
    """Return one row per crash when a crash ID exists, plus import counts."""
    cols = {key: _find(frame.columns, key) for key in ALIASES}
    missing = [name for name in ("latitude", "longitude") if not cols[name]]
    if missing:
        raise ValueError("This file needs latitude and longitude columns to place crashes on the map.")
    if not cols["street1"]:
        raise ValueError("This file needs a road, street, or location column so crashes can be grouped by road.")

    out = pd.DataFrame(index=frame.index)
    out["latitude"] = pd.to_numeric(frame[cols["latitude"]], errors="coerce")
    out["longitude"] = pd.to_numeric(frame[cols["longitude"]], errors="coerce")
    valid = (out["latitude"].between(-90, 90) & out["longitude"].between(-180, 180))
    out = out.loc[valid].copy()
    if out.empty:
        raise ValueError("No rows have valid latitude/longitude values in this file.")

    first = frame.loc[out.index, cols["street1"]].map(lambda v: _text(v, "Road not named"))
    if cols["street2"]:
        second = frame.loc[out.index, cols["street2"]].map(lambda v: _text(v, ""))
        out["road"] = [f"{a} at {b}" if b else a for a, b in zip(first, second)]
    else:
        out["road"] = first
    if cols["crash_type"]:
        out["crash_type"] = frame.loc[out.index, cols["crash_type"]].map(_clean_crash_type)
    else:
        out["crash_type"] = ""
    if cols["serious"]:
        raw_severity = frame.loc[out.index, cols["serious"]]
        numeric_severity = pd.to_numeric(raw_severity, errors="coerce")
        if numeric_severity.notna().any():
            out["serious"] = numeric_severity.fillna(0).gt(0).astype(int)
        else:
            severity = raw_severity.astype(str).str.casefold()
            out["serious"] = severity.str.contains(r"fatal|serious|killed|death|major", regex=True).astype(int)
    else:
        out["serious"] = 0
    if cols["area"]:
        out["area"] = frame.loc[out.index, cols["area"]].map(lambda v: _text(v, dataset_name))
    else:
        out["area"] = dataset_name
    if cols["date"]:
        out["date"] = pd.to_datetime(frame.loc[out.index, cols["date"]], errors="coerce")
    else:
        out["date"] = pd.NaT

    source_rows = len(frame)
    valid_location_rows = len(out)
    before = len(out)
    if cols["crash_id"]:
        ids = frame.loc[out.index, cols["crash_id"]].astype(str).str.strip()
        has_id = ids.ne("") & ~ids.str.casefold().isin(("nan", "none", "null"))
        identified = out.loc[has_id].copy()
        identified["_id"] = ids.loc[has_id]
        # Many public serious-collision datasets store one row per injured person.
        identified = (identified.groupby("_id", as_index=False)
                      .agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"),
                           road=("road", "first"), crash_type=("crash_type", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
                           serious=("serious", "max"), area=("area", "first"), date=("date", "first")))
        unidentified = out.loc[~has_id]
        out = pd.concat([identified.drop(columns="_id"), unidentified], ignore_index=True)
    removed = before - len(out)
    return out, {
        "source_rows": source_rows,
        "valid_location_rows": valid_location_rows,
        "invalid_location_rows": source_rows - valid_location_rows,
        "crashes": len(out),
        "duplicate_rows": removed,
    }


def record_band(count, all_counts, low_q=0.5, high_q=0.9):
    """Classify a road by its recorded count relative to the comparison set."""
    counts = pd.to_numeric(pd.Series(all_counts), errors="coerce").dropna()
    if counts.empty:
        return "Moderate", "caution"

    low_cut = counts.quantile(low_q, interpolation="lower")
    high_cut = max(counts.quantile(high_q, interpolation="lower"), low_cut + 1)
    if count <= low_cut:
        return "Fewer records", "safe"
    if count > high_cut:
        return "Most records", "risky"
    return "Moderate", "caution"
