#!/usr/bin/env python3
"""
AIS Step 1 - data inventory and cleaning.

Usage:
    python ais_clean.py ais_2026-09-02_type_A.csv                 # uses vessels.csv next to it if present
    python ais_clean.py ais_2026-09-02_type_A.csv --vessels path/to/vessels.csv
    python ais_clean.py ais.csv --out out_dir --drop-flagged

Steps (each one is skipped, with a note in the report, if the data needed for it is missing):
  1. Null rate for every field (raw, and after ITU sentinels -> NaN)
  2. ITU "not available" sentinel counts: lat 91, lon 181, sog 102.3, cog 360, heading 511, rot -128
  3. Duplicates on (track_id, timestamp): keep the row that comes LATER in the file (README rule)
  4. Timestamps -> UTC, then sort each track chronologically
  5. vessels.csv match: the date in the file name / data and every track_id are looked up in
     vessels.csv to confirm that the track_id is the same ship (same static attributes on every
     date, listed for this date, time window agrees)
  6. Static data (from vessels.csv or the AIS file): consistency per track_id, and impossible
     dimensions (length 0, length > 450 m, beam > 70 m, beam > length) -> set to NaN and flag
  7. Distribution of the time between consecutive reports per track
  8. Logic checks (kinematic plausibility), each row gets a "logic_flags" value:
       sog_spike       SOG jumps for a single report and comes back (>= 2 kn vs both neighbours)
       sog_accel       SOG changes faster than a ship can accelerate (> 0.5 kn/s and >= 1 kn)
       time_shift      position is on the track but ~10-30 s ahead/behind its timestamp
       pos_outlier     position is off the track sideways (> 50 m from where neighbours put it)
       pos_jump        implied speed between reports is impossible (> 50 kn or SOG + 10 kn)
       stale_position  same position as the previous report while SOG >= 3 kn
       sog_vs_track    SOG disagrees with the speed measured from positions (> 3 kn and > 30 %)
       cog_vs_track    COG disagrees with the direction of travel (> 45 deg, SOG >= 3 kn)
       heading_vs_cog  heading and COG differ by > 45 deg while SOG >= 3 kn (drift or bad heading)
       heading_rate    heading turns faster than 2 deg/s
       rot_formula     rot_deg_min does not match the ITU formula from rot_raw
       rot_vs_heading  ROT says one turn direction, the heading change says the other
  9. Plots (plots.png)

All input is treated as AIS class A - there is no A/B split.

Outputs:
  <input>_clean.csv               the cleaned data (+ logic_flags column), next to the input file
  <input>_report/ (or --out):     report.txt, null_rates.csv, sentinels.csv, duplicates_removed.csv,
                                  vessel_match.csv, static_issues.csv, dt_distribution.csv,
                                  dt_per_track.csv, logic_flags.csv, logic_flags_per_track.csv,
                                  plots.png (needs matplotlib, turn off with --no-plot)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config
ID_CANDIDATES = ["track_id", "mmsi", "MMSI", "id"]
TS_CANDIDATES = ["ts", "timestamp", "time", "datetime", "basedatetime", "BaseDateTime"]

# ITU-R M.1371 "not available" codes. Key = canonical name, value = (column aliases, code)
SENTINELS = {
    "lat":     (["lat", "latitude", "LAT"], 91.0),
    "lon":     (["lon", "longitude", "LON"], 181.0),
    "sog":     (["sog", "SOG"], 102.3),
    "cog":     (["cog", "COG"], 360.0),
    "heading": (["heading", "true_heading", "Heading"], 511.0),
    "rot":     (["rot_raw", "rot", "ROT"], -128.0),
}

STATIC_ALIASES = {
    "length":    ["length_m", "length", "Length", "loa", "len", "boy"],
    "beam":      ["beam_m", "beam", "width", "Width", "Beam", "en"],
    "ship_type": ["ship_type", "shiptype", "VesselType", "vessel_type", "tip"],
    "draught":   ["draft_m", "draught", "draft", "Draft", "Draught"],
}
MAX_LENGTH_M = 450
MAX_BEAM_M = 70

# vessels.csv column aliases
V_ID = ["track_id", "trackid", "track", "vessel_id", "id", "mmsi", "MMSI"]
V_DATE = ["date", "day", "ais_date", "file_date", "Date", "tarih", "gun"]
V_START = ["first_ts", "start_ts", "ts_start", "t_start", "start", "first_seen", "ts", "timestamp"]
V_END = ["last_ts", "end_ts", "ts_end", "t_end", "end", "last_seen"]
V_IDENTITY = ["ais_class", "name", "shipname", "vessel_name", "imo", "IMO", "callsign", "call_sign"]
VESSEL_TIME_TOL_S = 600          # AIS track may start/end up to 10 min outside the vessels.csv window

# logic-check thresholds
LOGIC = dict(
    sog_spike_kn=2.0,            # single report differs from both neighbours by at least this
    sog_spike_neigh_kn=1.0,      # ... while the two neighbours agree within this
    accel_kn_s=0.5,              # faster SOG change than this is not possible for a large ship
    accel_min_kn=1.0,            # ... and the change must be at least this big
    offtrack_m=50.0,             # distance from the position interpolated from the neighbours
    max_speed_kn=50.0,           # implied speed between two reports
    jump_margin_kn=10.0,         # implied speed > reported SOG + this
    jump_min_m=50.0,
    span_max_s=120.0,            # sog/cog vs track: compare over neighbours at most this far apart
    sog_track_kn=3.0, sog_track_rel=0.30,
    cog_track_deg=45.0, moving_kn=3.0, span_min_m=30.0,
    hdg_cog_deg=45.0,
    hdg_rate_deg_s=2.0,
    rot_formula_tol=0.5,         # deg/min
    rot_conflict_deg_min=10.0,
)
HARD_FLAGS = ["sog_spike", "time_shift", "pos_outlier", "pos_jump", "stale_position"]  # --drop-flagged

DT_BINS = [-0.1, 0, 2, 5, 10, 30, 60, 180, 360, 600, 3600, np.inf]
DT_LABELS = ["0 s (same ts)", "1-2 s", "3-5 s", "6-10 s", "11-30 s", "31-60 s",
             "1-3 min", "3-6 min", "6-10 min", "10-60 min", "> 60 min"]


# ---------------------------------------------------------------- helpers
def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def to_utc(series):
    """Epoch seconds / milliseconds or date strings -> tz-aware UTC timestamps."""
    if pd.api.types.is_numeric_dtype(series):
        unit = "ms" if series.dropna().median() > 1e11 else "s"
        return pd.to_datetime(series, unit=unit, utc=True)
    return pd.to_datetime(series, utc=True, errors="coerce")


class Report:
    def __init__(self, quiet=False):
        self.lines = []
        self.quiet = quiet

    def h(self, title):
        self.add("", "=" * 70, title, "=" * 70)

    def add(self, *lines):
        for l in lines:
            if not self.quiet:
                print(l)
            self.lines.append(str(l))

    def table(self, df):
        self.add(df.to_string())

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- steps
def null_rates(df):
    return pd.DataFrame({
        "n_null": df.isna().sum(),
        "null_pct": (df.isna().mean() * 100).round(3),
    })


def count_and_null_sentinels(df, rep):
    rows = []
    for name, (aliases, code) in SENTINELS.items():
        col = pick(df, aliases)
        if col is None:
            rows.append({"field": name, "column": "-", "itu_code": code, "count": np.nan,
                         "note": "column not in file - skipped"})
            continue
        hit = np.isclose(df[col], code, atol=1e-6) & df[col].notna()
        n = int(hit.sum())
        df.loc[hit, col] = np.nan
        note = ""
        if name == "rot":
            # also report the +-127 codes (turning >5 deg/30 s, no turn indicator) - valid, not "n/a"
            note = f"rot +-127 (no turn indicator, kept): {int(df[col].abs().eq(127).sum())}"
        rows.append({"field": name, "column": col, "itu_code": code, "count": n, "note": note})

    # values outside the valid ITU range that are not the official sentinel
    ranges = {"lat": (-90, 90), "lon": (-180, 180), "sog": (0, 102.2),
              "cog": (0, 359.9), "heading": (0, 359)}
    oor = []
    for name, (lo, hi) in ranges.items():
        col = pick(df, SENTINELS[name][0])
        if col is None:
            continue
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        if bad.any():
            oor.append(f"  {col}: {int(bad.sum())} other out-of-range values -> set to NaN")
            df.loc[bad, col] = np.nan
    t = pd.DataFrame(rows)
    rep.table(t.set_index("field"))
    if t["count"].fillna(0).sum() == 0:
        rep.add("No sentinel codes found. If the null rates are > 0, the provider has probably "
                "already turned them into empty cells.")
    rep.add(*oor) if oor else rep.add("No other out-of-range values.")
    return t


def dedupe(df, id_col, ts_col, rep):
    df = df.copy()
    df["_file_order"] = np.arange(len(df))
    is_dup = df.duplicated([id_col, ts_col], keep=False)
    removed_mask = df.duplicated([id_col, ts_col], keep="last")  # keep the later row in the file
    exact = df.drop(columns="_file_order").duplicated(keep=False)
    rep.add(f"Rows sharing (track_id, timestamp): {int(is_dup.sum())} "
            f"in {int(df[is_dup].groupby([id_col, ts_col]).ngroups)} groups")
    rep.add(f"  of which fully identical rows: {int((is_dup & exact).sum())}")
    rep.add(f"Rows removed (kept the later row in the file): {int(removed_mask.sum())}")
    if is_dup.any():
        per_track = df[removed_mask].groupby(id_col).size().rename("removed")
        rep.add("Removed rows per track:")
        rep.table(per_track.to_frame())
    removed = df[removed_mask].drop(columns="_file_order")
    return df[~removed_mask], removed


def static_checks(df, id_col, static_df, rep, outdir, static_label=""):
    """static_df: vessel rows (already keyed on id_col) or None -> look in the AIS file itself."""
    if static_df is not None:
        static_df = static_df.copy()
    static_path = static_label
    cols = {}
    for canon, aliases in STATIC_ALIASES.items():
        src = static_df if static_df is not None else df
        c = pick(src, aliases)
        if c is not None:
            cols[canon] = c
    if not cols:
        rep.add("SKIPPED: no length/beam/type/draught columns in vessels.csv or in the AIS file.")
        return df

    src = static_df if static_df is not None else df
    rep.add(f"Static columns used: {cols}" + (f" (from {static_path})" if static_path else ""))

    # 1) consistency: does any value change within a track_id?
    nun = src.groupby(id_col)[list(cols.values())].nunique(dropna=True)
    changing = nun[(nun > 1).any(axis=1)]
    if changing.empty:
        rep.add("Consistency: CONSISTENT - no track_id has more than one value for "
                + ", ".join(cols) + " (no mode assignment needed).")
    else:
        rep.add(f"Consistency: {len(changing)} track_id(s) have changing values -> "
                "replaced with the per-track mode:")
        rep.table(changing)
        for c in cols.values():
            mode = src.groupby(id_col)[c].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
            src[c] = src[id_col].map(mode)

    # 2) impossible dimensions
    L, B = cols.get("length"), cols.get("beam")
    flags = pd.DataFrame(index=src.index)
    if L:
        flags["length_le_0"] = src[L].notna() & (src[L] <= 0)
        flags[f"length_gt_{MAX_LENGTH_M}"] = src[L] > MAX_LENGTH_M
    if B:
        flags["beam_le_0"] = src[B].notna() & (src[B] <= 0)
        flags[f"beam_gt_{MAX_BEAM_M}"] = src[B] > MAX_BEAM_M
    if L and B:
        flags["beam_gt_length"] = src[B] > src[L]
        # very slender hulls (e.g. 170 m x 2 m) - suspicious, flagged only
        flags["ratio_LB_gt_12"] = (src[L] / src[B].replace(0, np.nan)) > 12
    rep.add("Rows / records flagged:")
    rep.table(flags.sum().rename("n").to_frame())
    any_flag = flags.any(axis=1)
    issues = src.loc[any_flag, [id_col] + list(cols.values())].copy()
    issues["flags"] = flags[any_flag].apply(lambda r: ",".join(r.index[r]), axis=1)
    issues.drop_duplicates().to_csv(outdir / "static_issues.csv", index=False)

    # fix: impossible dims -> NaN (the ratio flag is informational only)
    hard = flags.drop(columns=[c for c in flags if c.startswith("ratio")]).any(axis=1)
    if L:
        src.loc[hard, L] = np.nan
    if B:
        src.loc[hard, B] = np.nan
    rep.add(f"Impossible dimensions set to NaN in {int(hard.sum())} rows "
            "(details: static_issues.csv)")

    if static_df is not None:
        keep = src[[id_col] + list(cols.values())].drop_duplicates(id_col)
        df = df.drop(columns=[c for c in cols.values() if c in df.columns]) \
               .merge(keep, on=id_col, how="left")
        return df
    return src


# ---------------------------------------------------------------- vessels.csv
def _epoch_to_date(s):
    s = pd.to_numeric(s, errors="coerce")
    unit = "ms" if s.dropna().median() > 1e11 else "s"
    return pd.to_datetime(s, unit=unit, utc=True, errors="coerce")


def _to_time(s):
    if pd.api.types.is_numeric_dtype(s):
        return _epoch_to_date(s)
    return pd.to_datetime(s, utc=True, errors="coerce")


def load_vessels(path, rep):
    """Return vessels.csv with normalised columns: track_id (int-like str), v_date (YYYY-MM-DD),
    v_start / v_end (UTC) when available. Handles ids such as '17735_1792426268' (track_id_epoch)."""
    v = pd.read_csv(path)
    rep.add(f"vessels.csv: {path}  rows: {len(v)}  columns: {list(v.columns)}")
    idc = pick(v, V_ID)
    if idc is None:
        rep.add(f"SKIPPED: no id column {V_ID} in vessels.csv.")
        return None
    raw_id = v[idc].astype(str).str.strip()
    comp = raw_id.str.extract(r"^(\d+)_(\d{9,13})$")
    v["v_track_id"] = np.where(comp[0].notna(), comp[0], raw_id.str.replace(r"\.0$", "", regex=True))
    if comp[0].notna().any():
        rep.add(f"  id column '{idc}' holds '<track_id>_<epoch>' keys for {int(comp[0].notna().sum())} rows "
                "- split into track_id and start time.")

    datec, startc, endc = pick(v, V_DATE), pick(v, V_START), pick(v, V_END)
    nat = pd.Series(pd.NaT, index=v.index, dtype="datetime64[ns, UTC]")
    v["v_start"] = _to_time(v[startc]) if startc else nat
    if comp[1].notna().any():
        v["v_start"] = v["v_start"].fillna(_epoch_to_date(comp[1]))
    v["v_end"] = _to_time(v[endc]) if endc else nat
    if datec:
        v["v_date"] = pd.to_datetime(v[datec], errors="coerce").dt.strftime("%Y-%m-%d")
        src = f"column '{datec}'"
    elif v["v_start"].notna().any():
        v["v_date"] = v["v_start"].dt.strftime("%Y-%m-%d")
        src = "the start time"
    else:
        v["v_date"] = np.nan
        src = None
    rep.add(f"  track_id from '{idc}', date from {src or 'NOWHERE - matching on track_id only'}"
            + (f", start '{startc}'" if startc else "") + (f", end '{endc}'" if endc else ""))
    return v


def vessel_check(df, id_col, ais_dates, vessels, rep, outdir, raw_counts=None):
    """Confirm each AIS track_id against vessels.csv. Returns the vessel rows for this date,
    keyed on id_col, for the static checks."""
    v = vessels
    attrs = [c for c in [pick(v, a) for a in STATIC_ALIASES.values()] + [pick(v, V_IDENTITY)]
             if c is not None]
    has_date = v["v_date"].notna().any()
    v_day = v[v["v_date"].isin(ais_dates)] if has_date else v
    rep.add(f"Attributes used to recognise a ship: {attrs or 'none (only presence/time can be checked)'}")
    if has_date:
        rep.add(f"vessels.csv rows for {', '.join(ais_dates)}: {len(v_day)} "
                f"({v_day['v_track_id'].nunique()} track_ids). "
                f"Dates in vessels.csv: {v['v_date'].nunique()}")
        if v_day.empty:
            rep.add("  WARNING: vessels.csv has no rows for this date - check the file name / date.")

    span = df.groupby(id_col)["ts_utc"].agg(ais_first="min", ais_last="max", ais_points="size")
    span.index = span.index.astype(str)
    rows = []
    for tid, s in span.iterrows():
        today = v_day[v_day["v_track_id"] == tid]
        alld = v[v["v_track_id"] == tid]
        r = {"track_id": tid, "ais_points": s.ais_points,
             "ais_first": s.ais_first, "ais_last": s.ais_last,
             "in_vessels_this_date": len(today) > 0, "vessel_rows_this_date": len(today),
             "dates_in_vessels": alld["v_date"].nunique() if has_date else np.nan}
        problems = []
        if today.empty:
            problems.append("not in vessels.csv for this date" if has_date and not alld.empty
                            else "not in vessels.csv")
        # same ship? attributes must not differ on this date or across dates
        if attrs:
            if len(today) and (today[attrs].nunique(dropna=True) > 1).any():
                problems.append("conflicting attributes on this date")
            changing = [a for a in attrs if alld[a].nunique(dropna=True) > 1]
            if changing:
                problems.append("attributes differ across dates (" + ",".join(changing)
                                + ") - track_id may be reused by another ship")
            for a in attrs:
                vals = today[a].dropna().unique()
                r[a] = vals[0] if len(vals) == 1 else ("|".join(map(str, vals)) if len(vals) else np.nan)
        # time window
        st, en = today["v_start"].dropna(), today["v_end"].dropna()
        tol = pd.Timedelta(seconds=VESSEL_TIME_TOL_S)
        if len(st):
            r["vessel_start"] = st.min()
            if s.ais_first < st.min() - tol or (len(en) == 0 and abs(s.ais_first - st.min()) > tol):
                problems.append("AIS start does not match vessels.csv start")
        if len(en):
            r["vessel_end"] = en.max()
            if s.ais_last > en.max() + tol:
                problems.append("AIS ends after vessels.csv end")
        # completeness: vessels.csv n_positions = number of raw AIS rows of this track on this date
        npc = pick(v, ["n_positions", "n_points", "n_msgs", "count"])
        if npc and len(today) and raw_counts is not None:
            r["vessel_n_positions"] = int(today[npc].sum())
            r["raw_ais_rows"] = int(raw_counts.get(tid, 0))
            if r["vessel_n_positions"] != r["raw_ais_rows"]:
                problems.append(f"row count {r['raw_ais_rows']} != n_positions {r['vessel_n_positions']}")
        r["status"] = "confirmed" if not problems else "CHECK"
        r["problems"] = "; ".join(problems)
        rows.append(r)
    m = pd.DataFrame(rows)

    vd = v_day
    clsc = pick(v, ["ais_class", "class"])
    fcls = re.search(r"type[_\-]?([AB])(?![A-Za-z])", getattr(outdir, "name", ""), re.I)
    if clsc and fcls:
        vd = v_day[v_day[clsc].astype(str).str.upper() == fcls.group(1).upper()]
    extra = sorted(set(vd["v_track_id"]) - set(span.index)) if has_date else []
    m.to_csv(outdir / "vessel_match.csv", index=False)
    rep.add(f"AIS track_ids confirmed: {int((m.status == 'confirmed').sum())} / {len(m)}")
    show = m.loc[m.status != "confirmed", ["track_id", "ais_points", "problems"]]
    if len(show):
        rep.add("Track_ids to check:")
        rep.table(show.set_index("track_id"))
    if extra:
        rep.add(f"Info: {len(extra)} vessels" + (f" of class {fcls.group(1).upper()}" if clsc and fcls else "")
                + " are in vessels.csv for this date but not in this AIS file (normal if the file is a "
                f"subset): {', '.join(extra[:15])}{' ...' if len(extra) > 15 else ''}")
    rep.add("Details: vessel_match.csv")

    keep = v_day.copy()
    keep[id_col] = keep["v_track_id"]
    try:
        keep[id_col] = keep[id_col].astype(df[id_col].dtype)
    except (ValueError, TypeError):
        pass
    return keep.drop(columns=["v_track_id", "v_date", "v_start", "v_end"])


# ---------------------------------------------------------------- logic checks
def _hav_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def _bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def _angdiff(a, b):
    return ((a - b + 180) % 360 - 180)


def logic_checks(df, id_col, rep, outdir):
    """Adds a 'logic_flags' column (';'-separated) to df and writes logic_flags*.csv."""
    L = LOGIC
    KN = 0.514444
    lat, lon = pick(df, SENTINELS["lat"][0]), pick(df, SENTINELS["lon"][0])
    sog, cog = pick(df, SENTINELS["sog"][0]), pick(df, SENTINELS["cog"][0])
    hdg, rot = pick(df, SENTINELS["heading"][0]), pick(df, SENTINELS["rot"][0])
    rotd = pick(df, ["rot_deg_min", "rot_deg", "rot_dpm"])

    d = df.reset_index(drop=True).copy()
    t = (d["ts_utc"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    g = d.groupby(id_col, sort=False)
    sh = lambda s, k: s.groupby(d[id_col], sort=False).shift(k)
    F = pd.DataFrame(index=d.index)
    skipped = []

    tp, tn = sh(t, 1), sh(t, -1)
    dt_prev = t - tp

    # ---- SOG
    if sog:
        s, sp, sn = d[sog], sh(d[sog], 1), sh(d[sog], -1)
        up, un = s - sp, s - sn
        F["sog_spike"] = ((np.sign(up) == np.sign(un)) & (np.minimum(up.abs(), un.abs()) >= L["sog_spike_kn"])
                          & ((sp - sn).abs() <= L["sog_spike_neigh_kn"]))
        acc = up.abs() / dt_prev.replace(0, np.nan)
        F["sog_accel"] = ((up.abs() >= L["accel_min_kn"]) & (acc > L["accel_kn_s"])
                          & ~F["sog_spike"] & ~sh(F["sog_spike"].astype(float), 1).eq(1))
    else:
        skipped.append("SOG checks (no sog column)")

    # ---- positions: point vs position interpolated in time from its two neighbours
    if lat and lon:
        la, lo = d[lat], d[lon]
        lap, lop, lan, lon_n = sh(la, 1), sh(lo, 1), sh(la, -1), sh(lo, -1)
        f = (t - tp) / (tn - tp).replace(0, np.nan)
        elat, elon = lap + (lan - lap) * f, lop + (lon_n - lop) * f
        kx = 111320 * np.cos(np.radians(la))
        dx, dy = (lo - elon) * kx, (la - elat) * 110540
        res = np.hypot(dx, dy)
        brg_pn = np.radians(_bearing(lap, lop, lan, lon_n))
        along = dx * np.sin(brg_pn) + dy * np.cos(brg_pn)
        cross = -dx * np.cos(brg_pn) + dy * np.sin(brg_pn)
        # the bad point is the local maximum (its neighbours get a smaller, borrowed residual)
        peak = (res > L["offtrack_m"]) & (res >= sh(res, 1).fillna(0)) & (res >= sh(res, -1).fillna(0))
        F["time_shift"] = peak & (cross.abs() < 0.5 * along.abs())
        F["pos_outlier"] = peak & ~F["time_shift"]
        d["_shift_s"] = np.where(F["time_shift"] & (d[sog] > 0.5 if sog else False),
                                 along / ((d[sog] if sog else np.nan) * KN), np.nan)

        dist = _hav_m(lap, lop, la, lo)
        v_impl = dist / dt_prev.replace(0, np.nan) / KN
        ref = np.fmax(d[sog], sh(d[sog], 1)) if sog else pd.Series(0, index=d.index)
        near_off = F["time_shift"] | F["pos_outlier"]
        F["pos_jump"] = ((dist > L["jump_min_m"])
                         & ((v_impl > L["max_speed_kn"]) | (v_impl > ref + L["jump_margin_kn"]))
                         & ~near_off & ~sh(near_off.astype(float), 1).eq(1))
        # same position repeated while the ship is moving -> stale position
        F["stale_position"] = (dist < 1.0) & (dt_prev > 0) & (ref >= L["moving_kn"])

        # ---- SOG / COG vs track, measured over the clean neighbours only
        good = ~(F["time_shift"] | F["pos_outlier"] | F["pos_jump"] | F["stale_position"])
        gd = d[good].copy()
        gt = t[good]
        gg = lambda s, k: s.groupby(gd[id_col], sort=False).shift(k)
        span_t = gg(gt, -1) - gg(gt, 1)
        span_m = _hav_m(gg(gd[lat], 1), gg(gd[lon], 1), gg(gd[lat], -1), gg(gd[lon], -1))
        ok = (span_t > 0) & (span_t <= L["span_max_s"])
        v_span = span_m / span_t / KN
        F["sog_vs_track"] = False
        F["cog_vs_track"] = False
        if sog:
            diff = (gd[sog] - v_span).abs()
            bad = ok & (diff > L["sog_track_kn"]) & (diff > L["sog_track_rel"] * np.fmax(gd[sog], v_span))
            F.loc[bad[bad].index, "sog_vs_track"] = True
        if cog and sog:
            brg = _bearing(gg(gd[lat], 1), gg(gd[lon], 1), gg(gd[lat], -1), gg(gd[lon], -1))
            bad = (ok & (gd[sog] >= L["moving_kn"]) & (span_m >= L["span_min_m"])
                   & (_angdiff(gd[cog], brg).abs() > L["cog_track_deg"]))
            F.loc[bad[bad].index, "cog_vs_track"] = True
    else:
        skipped.append("position checks (no lat/lon)")

    # ---- heading
    if hdg:
        h = d[hdg]
        if cog and sog:
            F["heading_vs_cog"] = (d[sog] >= L["moving_kn"]) & (_angdiff(h, d[cog]).abs() > L["hdg_cog_deg"])
        dh = _angdiff(h, sh(h, 1))
        F["heading_rate"] = (dh.abs() / dt_prev.replace(0, np.nan)) > L["hdg_rate_deg_s"]
    else:
        skipped.append("heading checks (no heading column)")

    # ---- ROT
    if rot and rotd:
        r = d[rot]
        calc = np.sign(r) * (r / 4.733) ** 2
        F["rot_formula"] = (r.abs() < 127) & ((calc - d[rotd]).abs() > L["rot_formula_tol"])
    elif rot:
        skipped.append("rot_formula (no rot_deg_min column)")
    if rotd and hdg:
        hr = _angdiff(sh(d[hdg], -1), sh(d[hdg], 1)) / (tn - tp).replace(0, np.nan) * 60  # deg/min
        F["rot_vs_heading"] = ((d[rotd].abs() >= L["rot_conflict_deg_min"]) & (hr.abs() >= L["rot_conflict_deg_min"])
                               & (np.sign(d[rotd]) != np.sign(hr)) & ((tn - tp) <= 60))
    F = F.fillna(False).astype(bool)

    # ---- summary
    n = len(d)
    summ = pd.DataFrame({
        "rows": F.sum(),
        "pct": (F.mean() * 100).round(2),
        "tracks": [d.loc[F[c], id_col].nunique() for c in F],
    })
    rep.add(f"Thresholds: {L}")
    if skipped:
        rep.add("Skipped: " + "; ".join(skipped))
    rep.table(summ)
    any_flag = F.any(axis=1)
    rep.add(f"Rows with at least one flag: {int(any_flag.sum())} ({any_flag.mean() * 100:.2f}%)")
    if "time_shift" in F and F["time_shift"].any():
        ss = d.loc[F["time_shift"], "_shift_s"].dropna()
        rep.add(f"time_shift: position sits on the track but {ss.abs().median():.0f} s (median) "
                f"from its timestamp ({int((ss > 0).sum())} ahead, {int((ss < 0).sum())} behind) "
                "- most likely a timestamp error, not a GPS error.")
    if "sog_spike" in F and not F["sog_spike"].any():
        rep.add("sog_spike: no single-report SOG jumps found.")
    # which empty fields go together with the flags? (e.g. reports without heading)
    best = None
    for c in [hdg, rot, sog, cog]:
        if c and d[c].isna().sum() >= 10 and any_flag.any():
            na = d[c].isna()
            a, b = any_flag[na].mean() * 100, any_flag[~na].mean() * 100
            if a > 2 * b + 5 and (best is None or a > best[1]):
                best = (c, a, b)
    if best:
        c, a, b = best
        rep.add(f"Pattern: {a:.1f}% of rows with an empty '{c}' are flagged, vs {b:.1f}% of rows "
                f"with a '{c}' value - these reports likely come from another source / message type "
                "with a delayed timestamp.")

    labels = F.apply(lambda r: ";".join(r.index[r]), axis=1) if any_flag.any() else pd.Series("", index=d.index)
    d["logic_flags"] = labels.where(any_flag, "")
    per = F.groupby(d[id_col]).sum()
    per.insert(0, "points", d.groupby(id_col).size())
    per["flagged_pct"] = (any_flag.groupby(d[id_col]).mean() * 100).round(2)
    per.to_csv(outdir / "logic_flags_per_track.csv")
    rep.add("Per track:")
    rep.table(per)
    cols = [c for c in [id_col, "ts_utc", lat, lon, sog, cog, hdg, rot, rotd] if c] + ["logic_flags"]
    out = d.loc[any_flag, cols].copy()
    if "_shift_s" in d:
        out["time_shift_s"] = d.loc[any_flag, "_shift_s"].round(1)
    out.to_csv(outdir / "logic_flags.csv", index=False)
    rep.add("Details: logic_flags.csv, logic_flags_per_track.csv")
    return d.drop(columns=[c for c in ["_shift_s"] if c in d]), summ


def dt_distribution(df, id_col, rep, outdir, label=""):
    dt = df.groupby(id_col)["ts_utc"].diff().dt.total_seconds().dropna()
    if dt.empty:
        rep.add("Not enough points for an interval distribution.")
        return
    q = dt.quantile([.05, .25, .5, .75, .95, .99])
    rep.add(f"Intervals: n={len(dt)}  mean={dt.mean():.1f}s  std={dt.std():.1f}s  "
            f"min={dt.min():.0f}s  max={dt.max():.0f}s")
    rep.add("Percentiles: " + "  ".join(f"p{int(k*100)}={v:.0f}s" for k, v in q.items()))
    tab = pd.cut(dt, DT_BINS, labels=DT_LABELS).value_counts().reindex(DT_LABELS)
    tab = pd.DataFrame({"n": tab, "pct": (tab / len(dt) * 100).round(2)})
    rep.table(tab)
    tab.to_csv(outdir / f"dt_distribution{label}.csv")
    per = df.assign(dt=df.groupby(id_col)["ts_utc"].diff().dt.total_seconds()) \
            .groupby(id_col)["dt"].agg(n_points="size", median_s="median", mean_s="mean",
                                       p95_s=lambda s: s.quantile(.95), max_s="max")
    per["gaps_gt_10min"] = df.assign(dt=df.groupby(id_col)["ts_utc"].diff().dt.total_seconds()) \
                             .groupby(id_col)["dt"].apply(lambda s: int((s > 600).sum()))
    per.round(1).to_csv(outdir / f"dt_per_track{label}.csv")
    rep.add("Per track (median / p95 / max interval, s):")
    rep.table(per.round(1))


# ---------------------------------------------------------------- plots
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE = "#257de0"                              # single series colour


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_axisbelow(True)


def make_plots(nr_raw, df, id_col, outdir, src_name, rep, logic_summary=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        rep.add("SKIPPED plots: matplotlib is not installed (pip install matplotlib).")
        return

    d = df.copy()
    d["_t"] = pd.to_datetime(d["ts_utc"], utc=True)
    d["dt"] = d.groupby(id_col)["_t"].diff().dt.total_seconds()

    has_logic = logic_summary is not None and len(logic_summary)
    if has_logic:
        fig = plt.figure(figsize=(14, 15), facecolor="white")
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.75])
        axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
        ax_logic = fig.add_subplot(gs[2, :])
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), facecolor="white")
    fig.suptitle(f"AIS step 1 - data inventory  ({src_name})", x=0.06, ha="left",
                 fontsize=14, color=INK, fontweight="bold")

    # 1) null rate per field
    ax = axes[0, 0]
    s = nr_raw["null_pct"].sort_values()
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:.2f}%", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(s.max() * 1.2, 1))
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("empty values, % of rows (raw file)", fontsize=9, color=INK2)
    _style(ax, "Empty values per field")

    # 2) distribution of time between reports (binned)
    ax = axes[0, 1]
    x = np.arange(len(DT_LABELS))
    dt = d["dt"].dropna()
    pct = pd.cut(dt, DT_BINS, labels=DT_LABELS).value_counts().reindex(DT_LABELS) / len(dt) * 100
    ax.bar(x, pct.values, width=0.85, color=BLUE)
    for xi, v in zip(x, pct.values):
        if v >= 0.5:
            ax.text(xi, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, DT_LABELS, rotation=35, ha="right")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_ylabel("% of intervals", fontsize=9, color=INK2)
    med = d["dt"].median()
    _style(ax, f"Time between consecutive reports (median {med:.0f} s)")

    # 3) per-track median vs p95 interval
    ax = axes[1, 0]
    per = d.groupby(id_col)["dt"].agg(median="median", p95=lambda s: s.quantile(.95), mx="max")
    per = per.sort_values("p95")
    y = np.arange(len(per))
    ax.hlines(y, per["median"], per["p95"], color=GRID, lw=2)
    ax.scatter(per["median"], y, s=40, color="#84b9f3", zorder=3, label="median", edgecolor="white", lw=1.5)
    ax.scatter(per["p95"], y, s=40, color="#1757ac", zorder=3, label="95th percentile", edgecolor="white", lw=1.5)
    ax.set_yticks(y, per.index.astype(str))
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300], ["1 s", "3 s", "10 s", "30 s", "100 s", "300 s"])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_ylabel(id_col, fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, "Report interval per track (log scale)")

    # 4) track map
    ax = axes[1, 1]
    lat_c, lon_c = pick(d, SENTINELS["lat"][0]), pick(d, SENTINELS["lon"][0])
    for _, t in d.groupby(id_col):
        ax.plot(t[lon_c], t[lat_c], color=BLUE, lw=1, alpha=0.8)
    ax.set_aspect(1 / np.cos(np.radians(d[lat_c].mean())))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("longitude", fontsize=9, color=INK2)
    ax.set_ylabel("latitude", fontsize=9, color=INK2)
    _style(ax, f"Cleaned tracks ({d[id_col].nunique()} tracks, {len(d):,} points)")

    # 5) logic-check flags
    if has_logic:
        ax = ax_logic
        s = logic_summary.sort_values("pct")
        ax.barh(s.index, s["pct"], color=BLUE, height=0.6)
        top = max(s["pct"].max(), 0.5)
        for y, (p, n, k) in enumerate(zip(s["pct"], s["rows"], s["tracks"])):
            ax.text(p + top * 0.01, y, f"{p:.2f}%  ({n} rows, {k} tracks)", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, top * 1.35)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_xlabel("% of reports flagged", fontsize=9, color=INK2)
        _style(ax, "Logic checks - reports flagged per check")

    fig.tight_layout(rect=(0, 0, 1, 0.96 if not has_logic else 0.97), h_pad=3, w_pad=3)
    path = outdir / "plots.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    rep.add(f"Plots saved: {path}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--vessels", "--static", dest="vessels", type=Path,
                    help="vessels.csv (default: vessels.csv in the same folder as the input, if it exists)")
    ap.add_argument("--out", type=Path, help="folder for the report files (default <input>_report/)")
    ap.add_argument("--clean-out", type=Path, help="path of the clean CSV (default <input>_clean.csv)")
    ap.add_argument("--drop-flagged", action="store_true",
                    help="remove rows with " + ", ".join(HARD_FLAGS) + " from the clean CSV "
                         "(default: keep them, marked in the logic_flags column)")
    ap.add_argument("--no-plot", action="store_true", help="do not write plots.png")
    a = ap.parse_args()
    clean_file(a.csv, vessels=a.vessels, out=a.out, clean_out=a.clean_out,
               drop_flagged=a.drop_flagged, no_plot=a.no_plot)


def clean_file(csv, vessels=None, out=None, clean_out=None, drop_flagged=False, no_plot=False,
               quiet=False):
    """Run steps 1-9 on one AIS file. Returns the cleaned DataFrame (ts_utc as UTC datetime,
    logic_flags column) - used by preprocess.py."""
    csv = Path(csv)
    args = argparse.Namespace(csv=csv, vessels=Path(vessels) if vessels else None,
                              drop_flagged=drop_flagged, no_plot=no_plot)
    clean_path = Path(clean_out) if clean_out else csv.with_name(csv.stem + "_clean.csv")
    outdir = Path(out) if out else csv.with_name(csv.stem + "_report")
    outdir.mkdir(parents=True, exist_ok=True)
    rep = Report(quiet=quiet)

    raw = pd.read_csv(args.csv)
    id_col, ts_col = pick(raw, ID_CANDIDATES), pick(raw, TS_CANDIDATES)
    if id_col is None or ts_col is None:
        raise SystemExit(f"Need an id column {ID_CANDIDATES} and a time column {TS_CANDIDATES}; got {list(raw.columns)}")

    rep.h("0. FILE")
    rep.add(f"File: {args.csv}", f"Rows: {len(raw)}   Columns: {list(raw.columns)}",
            f"Id column: {id_col} (no MMSI - the track id is the identity)" if id_col != "mmsi" else "",
            f"Unique tracks: {raw[id_col].nunique()}")

    # ---- 1. null rates
    rep.h("1. NULL RATE PER FIELD (raw)")
    nr = null_rates(raw)
    rep.table(nr)

    df = raw.copy()

    # ---- 3. ITU sentinels
    rep.h("2. ITU 'NOT AVAILABLE' CODES")
    sent = count_and_null_sentinels(df, rep)
    sent.to_csv(outdir / "sentinels.csv", index=False)
    rep.add("", "Null rate after sentinels -> NaN:")
    nr2 = null_rates(df)
    rep.table(nr2)
    pd.concat({"raw": nr, "after_sentinels": nr2}, axis=1).to_csv(outdir / "null_rates.csv")

    # ---- 3. duplicates (in ORIGINAL file order, before any sort)
    rep.h("3. DUPLICATES ON (track_id, timestamp) - keep the later row (README)")
    df, removed = dedupe(df, id_col, ts_col, rep)
    removed.to_csv(outdir / "duplicates_removed.csv", index=False)

    # ---- 4. UTC + chronological sort
    rep.h("4. TIMESTAMPS -> UTC, SORT PER TRACK")
    df["ts_utc"] = to_utc(df[ts_col])
    bad_ts = df["ts_utc"].isna().sum()
    if bad_ts:
        rep.add(f"Unparseable timestamps dropped: {int(bad_ts)}")
        df = df[df["ts_utc"].notna()]
    out_of_order = int((df.groupby(id_col)["ts_utc"].diff().dt.total_seconds() < 0).sum())
    rep.add(f"Out-of-order rows within tracks before sorting: {out_of_order}")
    df = df.sort_values([id_col, "ts_utc", "_file_order"], kind="stable").drop(columns="_file_order")
    rep.add(f"Time range (UTC): {df['ts_utc'].min()}  ->  {df['ts_utc'].max()}")

    # ---- 5. vessels.csv: date + track_id = same ship?
    rep.h("5. VESSELS.CSV MATCH (date + track_id -> same ship?)")
    m = re.search(r"(\d{4}-\d{2}-\d{2})", args.csv.name)
    file_date = m.group(1) if m else None
    data_dates = sorted(df["ts_utc"].dt.strftime("%Y-%m-%d").unique())
    rep.add(f"Date in file name: {file_date or 'none'}   dates in the data (UTC): {', '.join(data_dates)}")
    if file_date and data_dates != [file_date]:
        rep.add("  WARNING: the data dates do not match the file name date.")
    ais_dates = [file_date] if file_date else data_dates
    vessels_path = args.vessels or args.csv.with_name("vessels.csv")
    vessel_rows = None
    if vessels_path.exists():
        try:
            vessels = load_vessels(vessels_path, rep)
            if vessels is not None:
                vessel_rows = vessel_check(df, id_col, ais_dates, vessels, rep, outdir,
                                           raw_counts=raw[id_col].astype(str).value_counts().to_dict())
        except Exception as e:
            rep.add(f"vessels.csv step failed ({type(e).__name__}: {e}) - continuing without it.")
    else:
        rep.add(f"SKIPPED: {vessels_path} not found (use --vessels <path>).")

    # ---- 6. static
    rep.h("6. STATIC DATA (consistency + impossible dimensions)")
    df = static_checks(df, id_col, vessel_rows, rep, outdir,
                       static_label=str(vessels_path) if vessel_rows is not None else "")

    # ---- 7. logic checks (adds logic_flags to the clean file)
    rep.h("7. LOGIC CHECKS (kinematic plausibility)")
    logic_summary = None
    try:
        df, logic_summary = logic_checks(df, id_col, rep, outdir)
        if args.drop_flagged:
            hard = df["logic_flags"].str.contains("|".join(HARD_FLAGS), regex=True)
            df = df[~hard]
            rep.add(f"--drop-flagged: removed {int(hard.sum())} rows with {', '.join(HARD_FLAGS)}.")
    except Exception as e:
        rep.add(f"Logic checks failed ({type(e).__name__}: {e}) - clean file is written without flags.")

    # ---- save the cleaned data NOW, before the report-only steps,
    #      so an error in a chart or summary can never stop the clean file being written
    out_df = df.copy()
    out_df["ts_utc"] = out_df["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        out_df.to_csv(clean_path, index=False)
    except OSError as e:
        sys.exit(f"\nERROR: could not write the clean file {clean_path}\n  {e}\n"
                 "  Is it open in Excel, or is the folder read-only? Try --clean-out <path>.")
    rep.h("CLEAN FILE WRITTEN")
    rep.add(f"{clean_path}  ({len(out_df)} rows)")

    # ---- 8. interval distribution (report only)
    rep.h("8. TIME BETWEEN CONSECUTIVE REPORTS")
    try:
        dt_distribution(df, id_col, rep, outdir)
    except Exception as e:
        rep.add(f"Interval step failed ({type(e).__name__}: {e}) - clean file is already saved.")

    # ---- 9. plots (report only)
    if not args.no_plot:
        rep.h("9. PLOTS")
        try:
            make_plots(nr, out_df, id_col, outdir, args.csv.name, rep, logic_summary)
        except Exception as e:
            rep.add(f"Plot step failed ({type(e).__name__}: {e}) - clean file is already saved.")
    rep.h("DONE")
    rep.add(f"Rows in: {len(raw)}   rows out: {len(out_df)}",
            f"Cleaned data:  {clean_path}", f"Report folder: {outdir}")
    rep.save(outdir / "report.txt")
    return df


if __name__ == "__main__":
    main()
