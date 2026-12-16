#!/usr/bin/env python3
"""
preprocess.py - Bogaz Tanker Hackathonu preprocessing, starting from the raw daily AIS (ais_[date].csv).

Order (team rule):
  1. BASE RULE   read every ais_[date].csv and keep only ships that pass
                   class A and ship_type 80-89 and length >= 180 m, or class A and length >= 250 m
                 (class / type / size from vessels.csv for that date)
  2. SPLIT       by ship (track_id) into train / val / test, stratified by size class;
                 the open-scenario ships (acik_01-03) are forced into test
  3. PREPROCESS  the same steps on EVERY split, each split on its own:
                 step 1 cleaning (ITU codes, duplicates keep later row, UTC sort), step 2 static checks,
                 step 8 anomaly labels (before removal), step 3 kinematic consistency,
                 step 4 own gate segmentation 41.02 -> 41.22 (northbound) + quality filter,
                 step 5 30-s resampling + features (lane frame, map, traffic rule 8.4), step 6 map check
  4. TRAIN-ONLY  missing beam/draft medians, e-anomaly thresholds, augmentation (train passages only)

Run from the package root (veri/, kod/):
    python kod/preprocess.py --ais "veri/ais_csv/ais_*.csv" --vessels veri/vessels.csv
    python kod/preprocess.py --ais "veri/ais_csv/ais_*.csv" --vessels veri/vessels.csv --senaryolar senaryolar --genel-anomali

Inputs:
  --ais      ais_[date].csv files of ALL ships (track_id, ts, lat, lon, sog, cog, heading, rot_raw, rot_deg_min).
             The same files are the traffic for CPA/TCPA (rule 8.4 counts every ship). *_type_A.csv files are ignored.
  --vessels  vessels.csv (date, track_id, ship_type, ais_class, length_m, beam_m, draft_m ...)
  veri/eksen.csv, veri/statik_harita.geojson, veri/harita_kapsami.geojson, kod/bogaz.py, kod/harita_kontrol.py
  veri/gecis_katalogu.csv (optional): used only to CHECK our passages against the organisers' catalogue

Outputs (--out, default prep_out/):
  train_30s.csv, val_30s.csv, test_30s.csv   30-s steps of the quality passages of each split (features + targets)
  train_augment_30s.csv.gz                    lateral-offset copies of train passages
  splits/ships.csv, splits/{train,val,test,excluded}_passages.csv
  passages.csv, anomalies/<split>/, figures/, preprocess_report.txt
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
import ais_features as F                                                    # noqa: E402
from ais_clean import (Report, count_and_null_sentinels, logic_checks,      # noqa: E402
                       HARD_FLAGS, _style, INK, INK2, GRID, BLUE)

SEED = 42
OPEN_SCENARIOS = ["12781_1789187319", "16192_1788515442", "3832_1792672479"]   # acik_01-03
FINAL_L = (250, 279)
SINIF_ORDER = ["<180", "180–200", "200–250", "250+"]
SPLITS = ["train", "val", "test"]
INTERP_MAX_GAP_S = 60
Q_MAX_GAP_S, Q_MAX_GAP_SHARE = 180, 10.0      # organisers' filter (reproduces 459/461 catalogue decisions)
GECMIS_S = 300                                # scenario history length
MAX_PASSAGE_S = 4 * 3600
AUG_OFFSET_M = (15.0, 50.0)
AUG_K = (3, 5)
ORANGE, LIGHT, GREEN = "#f47230", "#c9c9c9", "#00b894"
AIS_RE = re.compile(r"ais_(\d{4}-\d{2}-\d{2})\.csv")


def size_class(L):
    return pd.cut(L, [0, 180, 200, 250, 1e9], right=False, labels=SINIF_ORDER).astype(str)


def ais_dosyalari(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = AIS_RE.fullmatch(Path(f).name)
        if m:
            out[m.group(1)] = f
    return out


# ================================================================ 1. base rule
def load_base_rule(files, v, min_len, rep):
    rep.h(f"1. BASE RULE - class A and (ship_type 80-89 and L >= {min_len:g} m, or L >= 250 m)")
    rows, stats, off = [], [], 0
    for day, f in files.items():
        d = pd.read_csv(f)
        d["_ord"] = off + np.arange(len(d))                 # global file order (duplicates: later row wins)
        off += len(d)
        d["file_date"] = day
        vd = v[v.date == day]
        tank = vd.ship_type.between(80, 89)
        rule = (vd.ais_class == "A") & ((tank & (vd.length_m >= min_len)) | (vd.length_m >= 250))
        ships = set(vd.loc[rule, "track_id"])
        keep = d[d.track_id.isin(ships)]
        stats.append({"date": day, "ships_in_ais": d.track_id.nunique(),
                      "ships_without_vessels_row": len(set(d.track_id) - set(vd.track_id)),
                      "rule_ships": keep.track_id.nunique(),
                      "rule_tankers": keep.track_id.isin(vd.loc[rule & tank, "track_id"]).sum() and
                      keep[keep.track_id.isin(vd.loc[rule & tank, "track_id"])].track_id.nunique(),
                      "rows_in": len(d), "rows_kept": len(keep)})
        rows.append(keep)
    s = pd.DataFrame(stats)
    base = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    rep.add(f"{len(files)} AIS day file(s): {int(s.rows_in.sum())} rows, kept {int(s.rows_kept.sum())} "
            f"({s.rows_kept.sum() / max(s.rows_in.sum(), 1) * 100:.1f}%); ships kept per day: "
            + ", ".join(f"{r.date} {r.rule_ships} ({r.rule_tankers} tankers)" for r in s.itertuples()))
    if s.ships_without_vessels_row.sum():
        rep.add(f"Ships without a vessels.csv row (no class/size -> cannot pass the rule): "
                f"{int(s.ships_without_vessels_row.sum())} ship-days")
    st = v[v.track_id.isin(base.track_id.unique())].sort_values("date").drop_duplicates("track_id", keep="last")
    st = st.set_index("track_id")
    st["sinif"] = size_class(st.length_m)
    st["tanker"] = st.ship_type.between(80, 89)
    rep.add(f"Ships in the base: {len(st)} ({int(st.tanker.sum())} tankers, {int((~st.tanker).sum())} other types "
            f"{st[~st.tanker].ship_type.astype(int).value_counts().to_dict()}); size classes "
            f"{st.sinif.value_counts().reindex(SINIF_ORDER).dropna().astype(int).to_dict()}")
    return base, st, s


# ================================================================ 2. split by ship
def split_ships(st, seed, test_frac, val_frac, rep, outdir):
    rep.h("2. SPLIT BY SHIP (before any preprocessing)")
    open_tr = {int(p.split("_")[0]) for p in OPEN_SCENARIOS}
    sp = pd.Series("", index=st.index, dtype=object)
    sp[sp.index.isin(open_tr)] = "test"
    rng = np.random.default_rng(seed)
    for cls in SINIF_ORDER:
        for tk in (True, False):                                  # stratify: size class x tanker
            ids = np.array(sorted(st.index[(st.sinif == cls) & (st.tanker == tk) & (sp == "")]))
            if not len(ids):
                continue
            rng.shuffle(ids)
            n_t = int(round(len(ids) * test_frac)) if len(ids) >= 3 else 0
            n_v = int(round((len(ids) - n_t) * val_frac)) if len(ids) - n_t >= 3 else 0
            sp[ids[:n_t]] = "test"
            sp[ids[n_t:n_t + n_v]] = "val"
    sp[sp == ""] = "train"
    st = st.assign(split=sp)
    st.reset_index()[["track_id", "split", "sinif", "tanker", "ship_type", "length_m", "draft_m"]] \
      .sort_values("track_id").to_csv(outdir / "splits" / "ships.csv", index=False)
    t = st.pivot_table(index="sinif", columns="split", values="ship_type", aggfunc="count", fill_value=0) \
          .reindex([c for c in SINIF_ORDER if c in set(st.sinif)])
    rep.table(t)
    in_base = sorted(open_tr & set(st.index))
    rep.add(f"Open-scenario ships in the base (forced to test): {in_base or 'none'}; not in the base "
            f"(outside the rule or not in these days): {sorted(open_tr - set(st.index))}")
    note(rep, f"split by ship (track_id), stratified by size class and tanker / other, seed {seed}, test {test_frac:.0%}, "
              f"val {val_frac:.0%} of the rest. Ships never appear in two splits. Everything below runs on each "
              "split separately; anything fitted (medians, thresholds, augmentation) comes from train only.")
    return st


# ================================================================ 3. per-split preprocessing
def base_clean(d):
    """Step 1: ITU codes -> NaN, duplicates (track_id, ts) keep the later row in the file, UTC, sort."""
    d = d.copy()
    q = Quiet()
    count_and_null_sentinels(d, q)
    fast = d.sog > F.SOG_FIZIK_MAX                     # physically impossible for these ships (incl. 102.2 = ">= 102.2")
    d.loc[d.sog >= F.GECERSIZ_SOG, "sog"] = np.nan
    d.loc[d.cog >= F.GECERSIZ_COG, "cog"] = np.nan
    d["sog_fizik_hatasi"] = fast.astype(int)
    d.loc[fast, "sog"] = np.nan
    dup = d.duplicated(["track_id", "ts"], keep="last")
    d = d[~dup].sort_values(["track_id", "ts", "_ord"], kind="stable").reset_index(drop=True)
    d["ts_utc"] = pd.to_datetime(d.ts, unit="s", utc=True)
    return d, int(dup.sum())


def static_checks(st):
    s = st
    iss = pd.DataFrame({"length missing": s.length_m.isna(), "beam missing": s.beam_m.isna(),
                        "beam > length": s.beam_m > s.length_m, "beam > 70 m": s.beam_m > 70,
                        "length > 450 m": s.length_m > 450, "L/B > 12": (s.length_m / s.beam_m) > 12,
                        "draft missing": s.draft_m.isna()})
    if {"a", "b", "c", "d"} <= set(s.columns):
        iss["a+b != length"] = s.length_m.notna() & ((s.a + s.b) != s.length_m)
        iss["c+d != beam"] = s.beam_m.notna() & ((s.c + s.d) != s.beam_m)
    return iss


def label_tracks(d, adir, max_passes=3):
    """Step 8: logic checks on whole ship tracks, repeated after removing hard errors."""
    hard_re = "|".join(HARD_FLAGS)
    b = d.copy()
    b["_rid"] = np.arange(len(b))
    labels = pd.Series("", index=b["_rid"].to_numpy())
    cur = b
    for n in range(1, max_passes + 1):
        lab, _ = logic_checks(cur.drop(columns=[c for c in ["logic_flags"] if c in cur]), "track_id", Quiet(), adir)
        new = lab.logic_flags.where(lab.logic_flags != "", None).dropna()
        if n > 1:
            new = new[new.str.contains(hard_re, regex=True)]
        if new.empty:
            break
        rid = lab.loc[new.index, "_rid"].to_numpy()
        labels.loc[rid] = [";".join(filter(None, sorted(set((a + ";" + c).split(";")))))
                           for a, c in zip(labels.loc[rid], new)]
        hard = lab.logic_flags.str.contains(hard_re, regex=True)
        if not hard.any():
            break
        cur = lab[~hard]
    out = d.copy()
    out["logic_flags"] = labels.to_numpy()
    for f in adir.glob("logic_flags*.csv"):
        f.unlink()
    if "sog_fizik_hatasi" in out:                      # label the impossible speeds too (raw material, criterion 20)
        fz = out.sog_fizik_hatasi == 1
        out.loc[fz, "logic_flags"] = (out.loc[fz, "logic_flags"] + ";sog_fiziksel").str.strip(";")
    out.loc[out.logic_flags != "", ["track_id", "ts", "lat", "lon", "sog", "cog", "heading", "rot_raw",
                                    "logic_flags"]].to_csv(adir / "logic_flags.csv", index=False)
    return out


def find_gates(tr):
    """Northbound passages of one ship: giris = first record with lat >= 41.02 after a record below it,
    cikis = first record with lat >= 41.22 (catalogue convention). Abort if it drops back below 41.02."""
    lat, ts = tr.lat.to_numpy(), tr.ts.to_numpy()
    out, i, n = [], 1, len(lat)
    while i < n:
        if lat[i - 1] < F.GIRIS_LAT <= lat[i]:
            j, ok = i, False
            while j < n:
                if lat[j] < F.GIRIS_LAT or ts[j] - ts[i] > MAX_PASSAGE_S:
                    break
                if lat[j] >= F.CIKIS_LAT:
                    ok = True
                    break
                j += 1
            if ok:
                out.append((i, j))
                i = j + 1
                continue
            i = max(j, i + 1)
            continue
        i += 1
    return out


def segment(lab):
    """Step 4 on the labelled split table: gate passages + the organisers' quality metrics (on raw records)."""
    rows = []
    for tid, tr in lab.dropna(subset=["lat", "lon"]).groupby("track_id", sort=False):
        tr = tr.reset_index(drop=True)
        for i, j in find_gates(tr):
            g = tr.iloc[i:j + 1]
            dt = np.diff(g.ts.to_numpy())
            dur = float(g.ts.iloc[-1] - g.ts.iloc[0])
            gap = float(dt[dt > 60].sum()) if len(dt) else 0.0
            stop = float(dt[(g.sog.to_numpy()[:-1] < 0.5)].sum()) if len(dt) else 0.0
            nfast = int(g["sog_fizik_hatasi"].sum()) if "sog_fizik_hatasi" in g else 0
            rows.append({"passage_id": f"{tid}_{int(g.ts.iloc[0])}", "track_id": tid,
                         "giris_ts": int(g.ts.iloc[0]), "cikis_ts": int(g.ts.iloc[-1]),
                         "gun": pd.to_datetime(g.ts.iloc[0], unit="s", utc=True).strftime("%Y-%m-%d"),
                         "sure_dk": round(dur / 60, 1), "kayit": len(g),
                         "medyan_sn": float(np.median(dt)) if len(dt) else np.nan,
                         "en_buyuk_sn": float(dt.max()) if len(dt) else np.nan,
                         "bosluk_sn": gap, "bosluk_orani": round(gap / dur * 100, 1) if dur else np.nan,
                         "ort_hiz_kn": round(float(g.sog.mean()), 1), "durma_dk": round(stop / 60, 1),
                         "sog_fizik_hatasi": nfast})
    p = pd.DataFrame(rows)
    if len(p):
        p["veri_hatasi"] = p.sog_fizik_hatasi > 0          # impossible speeds = corrupt stretch (positions jump too)
        p["egitime_uygun"] = (p.en_buyuk_sn <= Q_MAX_GAP_S) & (p.bosluk_orani <= Q_MAX_GAP_SHARE) & ~p.veri_hatasi
    return p


def passage_table(p, lab, drop, st, E, H, gunler):
    """Step 5: 30-s grid from giris_ts (= scenario step 0) to the first step north of 41.22; history from the
    300 s before giris (= scenario gecmis); features from ais_features (same code as calistir.py)."""
    parts, floor, maps = [], [], []
    clean = lab[~drop.to_numpy()]
    by_ship = dict(tuple(clean.groupby("track_id", sort=False)))
    raw_ship = dict(tuple(lab.groupby("track_id", sort=False)))
    for r in p[p.egitime_uygun].sort_values("giris_ts").itertuples():
        t0, t1 = float(r.giris_ts), float(r.cikis_ts)
        c, rw = by_ship[r.track_id], raw_ship[r.track_id]
        hist = F.gecmis_izgara(c[(c.ts >= t0 - GECMIS_S) & (c.ts < t0)], t0)
        sup = c[(c.ts >= t0) & (c.ts <= t1 + 120)]
        sup = pd.concat([rw[rw.ts == t0], sup]).drop_duplicates("ts").sort_values("ts")   # step 0 = giris record
        main = resample_passage(sup, t0, t1 + F.ADIM_SN)
        s = st.loc[r.track_id]
        trafik = gunler.trafik(t0 - 600, t1 + 120) if gunler is not None else None
        f = F.build_features(pd.concat([hist, main], ignore_index=True), t0, E, harita=H, trafik=trafik,
                             own_id=int(r.track_id), draft=s.draft_m if pd.notna(s.draft_m) else None)
        f = F.add_targets(f)
        f = f[f.adim >= 0].copy()
        f["trafik_var"] = int(trafik is not None)
        f.insert(0, "passage_id", r.passage_id)
        f.insert(1, "track_id", int(r.track_id))
        for col in ["sinif", "length_m", "beam_m", "draft_m", "ship_type", "split"]:
            f[col] = s[col]
        f["tanker"] = int(s.tanker)
        f["sample_weight"] = (2.0 if s.tanker else 1.0) * (1.5 if s.length_m >= 250 else 1.0)
        f["final_benzeri"] = int(FINAL_L[0] <= s.length_m <= FINAL_L[1] and s.tanker)
        parts.append(f)
        g = rw[(rw.ts >= t0) & (rw.ts <= t1)]
        try:
            m = F.iz_metrikleri(main[["ts", "lat", "lon", "sog"]], g[["ts", "lat", "lon", "sog"]], E)
            floor.append({"passage_id": r.passage_id, **{f"floor_{k}": v for k, v in m.items()}})
        except ValueError:
            pass
        ck, c30 = H.adim_kontrol(g.lat.to_numpy(), g.lon.to_numpy()), H.adim_kontrol(f.lat.to_numpy(), f.lon.to_numpy())
        maps.append({"passage_id": r.passage_id, "raw_grounding_steps": int(np.sum(ck["karaya_oturma"])),
                     "grid30_grounding_steps": int(np.sum(c30["karaya_oturma"])),
                     "raw_outside_map": int(np.sum(ck["kapsam_disi"])), "min_depth_m": f.derinlik_m.min(),
                     "min_dist_starboard_m": f.mesafe_sancak_m.min(), "min_dist_port_m": f.mesafe_iskele_m.min()})
    tab = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return tab, pd.DataFrame(floor), pd.DataFrame(maps)


def preprocess_split(name, rows, st, E, H, gunler, rep, out):
    """Steps 1-6 for one split. Returns everything the later steps need."""
    adir = out / "anomalies" / name
    adir.mkdir(parents=True, exist_ok=True)
    r = {"name": name}
    d, ndup = base_clean(rows)
    r["rows"], r["ships"], r["dups"] = len(d), d.track_id.nunique(), ndup
    r["sog_fast"] = int(d.sog_fizik_hatasi.sum())
    iss = static_checks(st[st.split == name])
    r["static"] = iss.sum()
    lab = label_tracks(d, adir)
    hard = lab.logic_flags.str.contains("|".join(HARD_FLAGS), regex=True)
    r["flags"] = lab.logic_flags.str.split(";").explode().replace("", np.nan).dropna().value_counts()
    r["hard_n"] = int(hard.sum())
    r["hard_noheading"] = hard[lab.heading.isna()].mean() if lab.heading.isna().any() else np.nan
    kq = Report()
    kin, cdiff, rot_bad = step3_kinematics(lab.assign(passage_id=lab.track_id), hard, kq)
    r["kin_lines"] = [l for l in kq.lines if l and not l.startswith("=") and not l.startswith("STEP")]
    p = segment(lab)
    p["split"] = name
    tab, floor, maps = passage_table(p, lab, hard, st, E, H, gunler) if len(p) else (pd.DataFrame(),) * 3
    if len(p):
        p = p.merge(floor, on="passage_id", how="left").merge(maps, on="passage_id", how="left")
    r.update(lab=lab, hard=hard, kin=kin, cdiff=cdiff, rot_bad=rot_bad, passages=p, tab=tab)
    return r


def report_splits(res, rep):
    rep.h("3. PREPROCESSING - SAME STEPS ON EACH SPLIT")
    t = pd.DataFrame({n: {"ships": r["ships"], "AIS rows": r["rows"], "duplicates removed (step 1)": r["dups"],
                          f"SOG > {F.SOG_FIZIK_MAX:g} kn emptied (step 1)": r["sog_fast"],
                          "hard errors removed (step 8)": r["hard_n"],
                          "northbound passages (step 4)": len(r["passages"]),
                          "passing quality filter": int(r["passages"].egitime_uygun.sum()) if len(r["passages"]) else 0,
                          "30-s steps (step 5)": len(r["tab"])} for n, r in res.items()})
    rep.table(t)
    rep.add("", "Step 2 - static issues of the ships per split:")
    rep.table(pd.DataFrame({n: r["static"] for n, r in res.items()}))
    rep.add("", "Step 8 - anomaly labels per split (rows; labelled before anything is removed, anomalies/<split>/):")
    rep.table(pd.DataFrame({n: r["flags"] for n, r in res.items()}).fillna(0).astype(int))
    rep.add("Hard errors (" + ", ".join(HARD_FLAGS) + ") are removed before resampling; share of rows without "
            "heading that are hard errors: " + ", ".join(f"{n} {r['hard_noheading']*100:.0f}%" for n, r in res.items()
                                                       if pd.notna(r["hard_noheading"])))
    for n, r in res.items():
        rep.add("", f"Step 3 - kinematic consistency ({n}):", *r["kin_lines"])
    rep.add("", f"Step 4 - quality filter: largest gap <= {Q_MAX_GAP_S} s and gap share (> 60 s) <= {Q_MAX_GAP_SHARE:g} % "
                "(the organisers' rule, computed on the raw records of the passage), and NO record with SOG > "
                f"{F.SOG_FIZIK_MAX:g} kn (such stretches also have jumping positions; = the catalogue's veri_hatasi).")
    for n, r in res.items():
        pp = r["passages"]
        if len(pp) and pp.veri_hatasi.any():
            rep.add(f"  {n}: excluded for impossible speeds: {', '.join(pp.loc[pp.veri_hatasi, 'passage_id'])}")
    allp = pd.concat([r["passages"] for r in res.values() if len(r["passages"])], ignore_index=True) \
        if any(len(r["passages"]) for r in res.values()) else pd.DataFrame()
    if len(allp):
        allp["egitime_uygun"] = allp["egitime_uygun"].fillna(False).astype(bool)
    if len(allp) and "raw_grounding_steps" in allp:
        q = allp[allp.egitime_uygun]
        rep.add(f"Step 5 - resampling floor (scorer metric, 30-s track vs raw AIS): path "
                f"{q.floor_yol_hatasi_m.median():.2f} m, time {q.floor_zaman_hatasi_sn.median():.2f} s, speed "
                f"{q.floor_hiz_hatasi_kn.median():.3f} kn (median)")
        rep.add(f"Step 6 - real passages touching unsafe water (land / DRVAL2 <= 10 m): raw "
                f"{int((q.raw_grounding_steps > 0).sum())}/{len(q)}, 30-s {int((q.grid30_grounding_steps > 0).sum())}/{len(q)}; "
                f"min distance to unsafe water {q[['min_dist_starboard_m', 'min_dist_port_m']].min().min():.0f} m")
    note(rep, "step 0 = giris_ts (first record north of 41.02), 300-s history as in the scenario gecmis, grid every "
              "30 s until the first step north of 41.22, lat/lon/SOG linear, COG circular, no extrapolation, gaps > 60 s "
              "marked. Heading / drift / ROT are analysis only (not in the simulation after step 0).")
    return allp


def compare_catalog(allp, path, rep):
    if not path or not Path(path).exists() or allp.empty:
        rep.add("Catalogue check skipped (no veri/gecis_katalogu.csv).")
        return
    c = pd.read_csv(path, dtype={"passage_id": str})
    days = set(allp.gun)
    c = c[c.gun.isin(days)]
    exact = allp.passage_id.isin(c.passage_id)
    rep.add(f"Catalogue check ({len(days)} day(s)): our passages {len(allp)}, catalogue passages of these days {len(c)} "
            f"(all tankers, all sizes); ours found in the catalogue with the SAME passage_id: {int(exact.sum())}")
    m = allp.merge(c[["passage_id", "egitime_uygun"]], on="passage_id", suffixes=("", "_kat"))
    if len(m):
        rep.add(f"  quality decision equal to the catalogue for {int((m.egitime_uygun == m.egitime_uygun_kat).sum())}/{len(m)}")
    other = allp[~exact]
    if len(other):
        rep.add("  ours not in the catalogue (non-tankers >= 250 m are never in it): " + ", ".join(other.passage_id))


# ================================================================ reused helpers
class Quiet(Report):
    def add(self, *lines):
        self.lines.extend(str(l) for l in lines)


def note(rep, decision):
    rep.add("DECISION: " + decision)


def resample_passage(raw, t0, t_end):
    """30-s grid t0, t0+30 ... up to the first step north of 41.22 (or the last record).
    Linear position / SOG, circular COG, no extrapolation; interp_gap_s = raw gap around each step."""
    t = raw.ts.to_numpy(float)
    grid = t0 + F.ADIM_SN * np.arange(int((min(t_end, t[-1]) - t0) // F.ADIM_SN) + 1)
    out = pd.DataFrame({"ts": grid, "adim": np.arange(len(grid))})
    for c in ["lat", "lon", "sog"]:
        ok = raw[c].notna().to_numpy()
        out[c] = np.interp(grid, t[ok], raw[c].to_numpy()[ok])
    ok = raw.cog.notna().to_numpy()
    out["cog"] = F.circ_interp(grid, t[ok], raw.cog.to_numpy()[ok])
    kk = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    gap = t[kk] - t[kk - 1]
    gap[np.isin(grid, t)] = 0
    out["interp_gap_s"] = gap
    out["interp_long_gap"] = (gap > INTERP_MAX_GAP_S).astype(int)
    north = np.flatnonzero(out.lat.to_numpy() >= F.CIKIS_LAT)
    if len(north):
        out = out.iloc[: north[0] + 1]
    return out


def ais_json_oku(path):
    """One veri/ais day file -> flat DataFrame (file order kept: vessel by vessel, positions in order)."""
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    parts = []
    for v in j["vessels"]:
        p = pd.DataFrame(v["positions"])
        if p.empty:
            continue
        for c in ["track_id", "ship_type", "ais_class", "length_m", "beam_m", "draft_m"]:
            p[c] = v.get(c)
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    for c in ["ts", "lat", "lon", "sog", "cog", "heading", "rot_raw", "rot_deg_min", "track_id", "ship_type",
              "length_m", "beam_m", "draft_m"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")                  # JSON null -> NaN
    return d


class AisGunleri:
    """Lazy access to raw AIS days (JSON or CSV with a YYYY-MM-DD in the name); keeps 3 days in memory."""

    def __init__(self, pattern):
        import re
        self.files = {}
        for f in sorted(glob.glob(pattern)):
            m = re.fullmatch(r"ais_(\d{4}-\d{2}-\d{2})\.(csv|json)", Path(f).name)   # not *_type_A.csv
            if m:
                self.files[m.group(1)] = f
        self._cache, self._prep = {}, {}

    def gun(self, day):
        if day not in self.files:
            return None
        if day not in self._cache:
            if len(self._cache) >= 3:
                self._cache.pop(next(iter(self._cache)))
            f = self.files[day]
            self._cache[day] = ais_json_oku(f) if f.endswith(".json") else pd.read_csv(f)
        return self._cache[day]

    def trafik(self, t_lo, t_hi):
        days = sorted({pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d") for t in (t_lo, t_hi)})
        if any(d not in self.files for d in days):
            return None                                   # incomplete coverage -> no traffic features
        key = tuple(days)
        if key not in self._prep:
            if len(self._prep) >= 3:
                self._prep.pop(next(iter(self._prep)))
            self._prep[key] = F.trafik_hazirla(pd.concat([self.gun(d) for d in days], ignore_index=True))
        return self._prep[key]


def step3_kinematics(lab, drop, rep):
    rep.h("STEP 3 - KINEMATIC CONSISTENCY")
    d = lab.copy()
    g = d.groupby("track_id")
    x, y = F.to_xy(d.lat, d.lon)
    px, py = F.to_xy(g.lat.shift(), g.lon.shift())
    dt = g.ts.diff()
    d["v_minus_sog"] = np.hypot(x - px, y - py) / dt / F.KNOT - d.sog
    d.loc[dt < 5, "v_minus_sog"] = np.nan
    c = d[~drop.to_numpy()].copy()
    gc = c.groupby("track_id")
    cx, cy = F.to_xy(c.lat, c.lon)
    qx, qy = F.to_xy(gc.lat.shift(), gc.lon.shift())
    cdt = gc.ts.diff()
    cdiff = pd.Series(np.hypot(cx - qx, cy - qy) / cdt / F.KNOT - c.sog, index=c.index)[cdt >= 5]
    raw = d.v_minus_sog.dropna()
    rep.add(f"Speed from positions - SOG (steps >= 5 s): |diff| > 3 kn in {(raw.abs() > 3).mean()*100:.2f}% raw, "
            f"{(cdiff.abs() > 3).mean()*100:.2f}% after removing step-8 errors")
    mv = d.sog >= F.MIN_SOG_ACI
    drift = pd.Series(F.wrap180(d.heading - d.cog), index=d.index)[mv & d.heading.notna()]
    rep.add(f"Drift heading - COG (SOG >= 2 kn): median {drift.median():.1f} deg, std {drift.std():.1f}, "
            f"p5/p95 {drift.quantile(.05):.1f}/{drift.quantile(.95):.1f}, |drift| > 10 deg {(drift.abs() > 10).mean()*100:.1f}%")
    r = d.rot_raw
    hr = pd.Series(F.wrap180(g.heading.shift(-1) - g.heading.shift()), index=d.index) / (g.ts.shift(-1) - g.ts.shift()) * 60
    trn = (hr.abs() >= 5) & r.notna()
    z = pd.DataFrame({"t": trn, "z": trn & (r == 0), "id": d.track_id}).groupby("id").sum()
    z["share"] = z.z / z.t.where(z.t > 0)
    rot_bad = set(z.index[z.share > 0.5])
    ok = (r.abs() < 127) & d.rot_deg_min.notna() & hr.notna() & ~d.track_id.isin(rot_bad)
    corr = np.corrcoef(d.rot_deg_min[ok], hr[ok])[0, 1] if ok.sum() > 10 else np.nan
    rep.add(f"ROT: empty {r.isna().mean()*100:.1f}%, +-127 {(r.abs() == 127).mean()*100:.1f}%; ships with ROT stuck "
            f"at 0 in turns: {len(rot_bad)} of {len(z)}; other ships ROT vs heading rate correlation {corr:.2f}")
    note(rep, "time_shift / jump reports removed (step 8). Drift and COG rate are NaN below 2 kn. Heading, drift "
              "and ROT describe the real ships (analysis, anomaly) but are NOT model inputs: after step 0 the "
              "simulation only knows lat/lon/sog/cog of the own ship.")
    d["drift_deg"] = np.where(mv, F.wrap180(d.heading - d.cog), np.nan)
    d["hdg_rate_deg_min"] = hr
    return d, cdiff, rot_bad


def step7_traffic(tab, rep):
    """At which CPA / TCPA do real captains start to react? Response = what the tanker does in the NEXT
    2 minutes (analysis only), compared with steps without a closing ship."""
    rep.h("STEP 7 - TRAFFIC CONTEXT (rule 8.4) AND REAL CAPTAINS' REACTION")
    t = tab[tab.trafik_var == 1].copy()
    if t.empty:
        rep.add("No passage with raw-AIS traffic coverage -> skipped (put the veri/ais day files in place).")
        return
    g = t.groupby("passage_id")
    t["lateral_2min_m"] = (g.e_m.shift(-4) - t.e_m).abs()
    t["dcog_1min_deg"] = pd.Series(F.wrap180(g.cog.shift(-2) - t.cog), index=t.index).abs()
    t["dsog_2min_kn"] = g.sog.shift(-4) - t.sog
    closing = t.min_cpa_nm.notna() & (t.min_tcpa_sn <= 600)
    t["cpa_bin"] = np.where(closing, pd.cut(t.min_cpa_nm, [0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.01]).astype(str), "no closing ship")
    agg = t.groupby("cpa_bin").agg(steps=("e_m", "size"), lateral_2min_m=("lateral_2min_m", "median"),
                                   turn_gt5deg_pct=("dcog_1min_deg", lambda s: (s > 5).mean() * 100),
                                   dsog_2min_kn=("dsog_2min_kn", "median"))
    rep.add(f"Passages with traffic coverage: {t.passage_id.nunique()} of {tab.passage_id.nunique()}; steps with "
            f"another ship within 2 nm: {(t.n_gemi_2nm > 0).mean()*100:.1f}%; with a closing ship (TCPA <= 10 min): "
            f"{closing.mean()*100:.1f}%")
    rep.add("Reaction in the next 2 min by min CPA of closing ships (TCPA <= 10 min):")
    rep.table(agg.round(2))
    base = agg.loc["no closing ship", "lateral_2min_m"] if "no closing ship" in agg.index else np.nan
    react = [b for b in agg.index if b != "no closing ship" and agg.loc[b, "steps"] >= 30
             and agg.loc[b, "lateral_2min_m"] > 1.3 * base]
    rep.add("Bins with > 1.3x the normal lateral movement (>= 30 steps): " + (", ".join(react) if react else
            "none yet - too few encounters; rerun with all 53 days"))
    note(rep, "risk thresholds for the risk score / safety layer come from this table; the CPA rows of calistir.py "
              "use ais_features.cpa_satirlari (rule 8.4, only ts <= T).")


def impute(tab, rep):
    tr = tab[tab.split == "train"].drop_duplicates("passage_id")
    for c in ["beam_m", "draft_m"]:
        med = tr.groupby("sinif")[c].median()
        tab[c] = pd.to_numeric(tab[c], errors="coerce").astype(float)
        miss = tab[c].isna()
        tab[c.replace("_m", "_imputed")] = miss.astype(int)
        if miss.any():                                   # pandas 3 / pyarrow: never assign an empty str array
            fill = pd.to_numeric(tab.loc[miss, "sinif"].astype(object).map(med.to_dict()), errors="coerce")
            tab.loc[miss, c] = fill.fillna(tr[c].median()).astype(float).to_numpy()
    lo, hi = tr.draft_m.min(), tr.draft_m.max()
    tab["draft_m"] = tab.draft_m.clip(lo, hi)
    tab["ukc_alt_m"] = tab.derinlik_m - tab.draft_m
    rep.add(f"Imputed from train medians: beam {int(tab.drop_duplicates('passage_id').beam_imputed.sum())} passages, "
            f"draft {int(tab.drop_duplicates('passage_id').draft_imputed.sum())}; draft clipped to train range "
            f"{lo}-{hi} m (also do this in calistir.py for final_07).")
    return tab


def e_thresholds(tab, outdir):
    tr = tab[(tab.split == "train") & tab.e_m.notna()].copy()
    tr["s_km"] = (tr.s_m // 1000).astype(int)
    by = tr.groupby(["sinif", "s_km"]).e_m.agg(n="size", p01=lambda s: s.quantile(.01),
                                                p99=lambda s: s.quantile(.99)).reset_index()
    cls = tr.groupby("sinif").e_m.quantile([.01, .99]).unstack()
    few = by.n < 30
    by.loc[few, "p01"] = by.loc[few, "sinif"].map(cls[0.01])
    by.loc[few, "p99"] = by.loc[few, "sinif"].map(cls[0.99])
    by.to_csv(outdir / "anomalies" / "e_thresholds.csv", index=False)
    t = tab.assign(s_km=(tab.s_m // 1000).astype("Int64")).merge(by[["sinif", "s_km", "p01", "p99"]],
                                                                 on=["sinif", "s_km"], how="left")
    return ((t.e_m < t.p01) | (t.e_m > t.p99)).astype(int).to_numpy()


def augment(tab, E, H, n_copies, seed, rot_max, rep):
    rng = np.random.default_rng(seed)
    tr = tab[tab.split == "train"]
    lo_t, hi_t = (-rot_max, rot_max) if rot_max else tuple(tr.target_dcog_deg.quantile([.005, .995]))
    keep_cols = ["passage_id", "track_id", "adim", "ts"] + [c for c in F.FEATURES_SIM if c in tab] + \
                ["sinif", "sample_weight", "final_benzeri"]
    out, n_drop = [], 0
    for pid, g in tr.groupby("passage_id", sort=False):
        g = g.reset_index(drop=True)
        br = np.radians(g.eksen_yon_deg.to_numpy() + 90)
        x, y = F.to_xy(g.lat, g.lon)
        traf = [c for c in g.columns if c.startswith(("gemi", "n_gemi", "min_cpa", "min_tcpa"))]
        for c in range(n_copies):
            off = rng.choice([-1, 1]) * rng.uniform(*AUG_OFFSET_M)
            k = int(rng.integers(AUG_K[0], AUG_K[1] + 1))
            la, lo = F.from_xy(x + off * np.sin(br), y + off * np.cos(br))
            a = g[["ts", "adim", "sog", "cog"]].copy()
            a["lat"], a["lon"] = la, lo
            f = F.build_features(a, float(g.ts.iloc[0]), E, harita=H, draft=g.draft_m.iloc[0])
            for col in ["passage_id", "track_id", "length_m", "beam_m", "draft_m", "sinif", "sample_weight",
                        "final_benzeri"] + traf:
                f[col] = g[col].to_numpy()
            f["ukc_alt_m"] = f.derinlik_m - f.draft_m
            x0, y0 = F.to_xy(la, lo)
            xt, yt = F.to_xy(g.lat.shift(-k), g.lon.shift(-k))
            brg = np.degrees(np.arctan2(xt - x0, yt - y0)) % 360
            f["target_dcog_deg"] = np.clip(F.wrap180(brg - g.cog.to_numpy()), lo_t, hi_t)
            f["target_dsog_kn"] = g.sog.shift(-1).to_numpy() - g.sog.to_numpy()
            chk = H.adim_kontrol(la, lo)
            bad = np.r_[False, np.asarray(chk["karaya_oturma"], bool)] | (f.mesafe_sancak_m < 1) | (f.mesafe_iskele_m < 1)
            n_drop += int(bad.sum())
            f = f[~bad.to_numpy()]
            f["passage_id"] = f"{pid}_aug{c:02d}"
            f["aug_offset_m"], f["aug_k"] = round(off, 1), k
            out.append(f[keep_cols + ["aug_offset_m", "aug_k"] + F.TARGETS])
    a = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    rep.add(f"{n_copies} copies per train passage, offset +-{AUG_OFFSET_M[0]:.0f}..{AUG_OFFSET_M[1]:.0f} m, label = COG "
            f"change towards the real track {AUG_K[0]}-{AUG_K[1]} steps ahead, capped to [{lo_t:.1f}, {hi_t:.1f}] deg "
            f"({'scenario rota_degisim_max' if rot_max else 'real train p0.5-p99.5'}): {len(a)} rows; "
            f"{n_drop} rows dropped because they touch unsafe water (harita check).")
    return a


def scenarios(sdir, tab, E, rep):
    rep.h("OPEN SCENARIOS (acik_*.json): physics limits, baseline")
    files = sorted(Path(sdir).glob("*.json"))
    if not files:
        rep.add(f"no json in {sdir}")
        return None, None
    rows, fizik = [], None
    for f in files:
        s = json.loads(f.read_text(encoding="utf-8"))
        fizik = fizik or s["fizik"]
        b = s["baslangic"]
        iz = F.baseline_kaptan(b, s["fizik"], E, t0=s["t0_ts"], cikis=s["bitis"]["cikis_enlemi"],
                               max_sure=s["bitis"]["max_sure_sn"])
        r = {"senaryo": s["senaryo_id"], "steps": len(iz)}
        if "gercek_iz" in s:
            r.update(F.iz_metrikleri(iz, pd.DataFrame(s["gercek_iz"]), E))
        rows.append(r)
    b = pd.DataFrame(rows)
    rep.add(f"fizik: {fizik}")
    rep.add("Baseline (rules 11.1, our replica) on the open scenarios:")
    rep.table(b.set_index("senaryo").round(2))
    real = tab.dropna(subset=["target_dcog_deg"])
    over_c = (real.target_dcog_deg.abs() > fizik["rota_degisim_max_derece"]).mean()
    over_v = (real.target_dsog_kn.abs() > fizik["hiz_degisim_max_kn"]).mean()
    rep.add(f"Real 30-s steps beyond the physics limits: COG {over_c*100:.2f}%, SOG {over_v*100:.2f}% -> the model "
            "output is clipped to the limits in calistir.py (allowed by rule 3).")
    return b, fizik


def genel_anomali(pattern, outdir, rep, vessels, max_gun=None):
    """Criterion 20: anomaly labels on the GENERAL raw AIS (all ships, A and B)."""
    rep.h("CRITERION 20 - ANOMALIES ON THE GENERAL RAW AIS (all ships)")
    days = AisGunleri(pattern)
    gd = outdir / "anomalies" / "genel"
    gd.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in list(days.files)[:max_gun]:
        d = days.gun(day).copy()
        d["_ord"] = np.arange(len(d))
        q = Quiet()
        inv = {"lat91": int((d.lat == 91).sum()), "lon181": int((d.lon == 181).sum()),
               "sog102.3": int((d.sog >= 102.2).sum()), "cog360": int((d.cog >= 360).sum()),
               "hdg511": int((d.heading == 511).sum()), "rot-128": int((d.rot_raw == -128).sum())}
        count_and_null_sentinels(d, q)
        d.loc[d.sog >= F.GECERSIZ_SOG, "sog"] = np.nan
        d.loc[d.cog >= F.GECERSIZ_COG, "cog"] = np.nan
        dup = d.duplicated(["track_id", "ts"], keep="last")
        d = d[~dup].sort_values(["track_id", "ts", "_ord"], kind="stable").reset_index(drop=True)
        d["ts_utc"] = pd.to_datetime(d.ts, unit="s", utc=True)
        vd = vessels[vessels.date == day].drop_duplicates("track_id").set_index("track_id")
        for c in ["ais_class", "ship_type"]:
            if c not in d:
                d[c] = d.track_id.map(vd[c]) if c in vd else np.nan
        d["ais_class"] = d["ais_class"].fillna("?")
        lab, _ = logic_checks(d, "track_id", q, gd)
        lab = lab[lab.logic_flags != ""]
        lab[["track_id", "ais_class", "ship_type", "ts", "lat", "lon", "sog", "cog", "heading", "logic_flags"]] \
            .to_csv(gd / f"flags_{day}.csv.gz", index=False, compression="gzip")
        ex = lab.assign(flag=lab.logic_flags.str.split(";")).explode("flag")
        r = {"date": day, "records": len(d), "ships": d.track_id.nunique(), "duplicates": int(dup.sum()), **inv}
        for (cls, fl), n in ex.groupby(["ais_class", "flag"]).size().items():
            r[f"{cls}:{fl}"] = int(n)
        rows.append(r)
    for f in gd.glob("logic_flags*.csv"):
        f.unlink()
    if not rows:
        rep.add("no raw AIS day files found")
        return
    s = pd.DataFrame(rows).fillna(0)
    s.to_csv(gd / "ozet_gunluk.csv", index=False)
    tot = s.drop(columns=["date"]).sum()
    rep.add(f"{len(s)} day(s), {int(tot.records)} records, duplicates (same ship + ts) {int(tot.duplicates)}; "
            "ITU codes: " + ", ".join(f"{k} {int(tot[k])}" for k in ["lat91", "lon181", "sog102.3", "cog360", "hdg511", "rot-128"]))
    fl = tot[[c for c in tot.index if ":" in c]].sort_values(ascending=False)
    rep.add("Flags by AIS class (rows): " + ", ".join(f"{k} {int(v)}" for k, v in fl.head(16).items()))
    note(rep, "flags are labels, nothing is deleted (anomalies/genel/flags_<date>.csv.gz). The thresholds are made for "
              "large ships; class B / small craft will show more sog_accel - read the counts per class.")


def figures(kin, cdiff, rot_bad, tab, cat, H, E, outdir, rep):
    import warnings
    warnings.filterwarnings("ignore", message="Tight layout not applied")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fd = outdir / "figures"
    fd.mkdir(exist_ok=True)

    # 1 kinematic consistency
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="white")
    bins = np.linspace(-10, 30, 81)
    a = ax[0]
    a.hist(kin.v_minus_sog.dropna().clip(-10, 30), bins=bins, color=ORANGE, label="raw reports")
    a.hist(cdiff.clip(-10, 30), bins=bins, color=BLUE, label="after removing step-8 errors")
    a.set_yscale("log")
    a.set_xlabel("speed from positions - SOG (kn), clipped -10..30", fontsize=9, color=INK2)
    a.legend(frameon=False, fontsize=8)
    a.yaxis.grid(True, color=GRID, lw=0.8)
    _style(a, "Position speed vs SOG (train ships)")
    a = ax[1]
    dr = kin.drift_deg.dropna()
    a.hist(dr.clip(-40, 40), bins=np.arange(-40, 41, 1), color=BLUE)
    a.axvline(0, color=INK2, lw=0.8)
    a.set_xlabel("heading - COG (deg), SOG >= 2 kn, clipped +-40", fontsize=9, color=INK2)
    a.yaxis.grid(True, color=GRID, lw=0.8)
    _style(a, f"Drift / crabbing (|>10 deg| {(dr.abs() > 10).mean()*100:.0f}%)")
    a = ax[2]
    ok = (kin.rot_raw.abs() < 127) & kin.rot_deg_min.notna() & kin.hdg_rate_deg_min.notna()
    st = kin.track_id.isin(rot_bad)
    smp = kin[ok].sample(min(20000, int(ok.sum())), random_state=0)
    for m, col, lab in [(~smp.track_id.isin(rot_bad), BLUE, "working ROT"), (smp.track_id.isin(rot_bad), ORANGE, "ROT stuck at 0")]:
        a.scatter(smp.hdg_rate_deg_min[m].clip(-40, 40), smp.rot_deg_min[m].clip(-40, 40), s=3, color=col,
                  alpha=0.25, lw=0, label=lab)
    a.plot([-40, 40], [-40, 40], color=INK2, lw=0.8, ls="--")
    a.set_xlabel("heading change rate (deg/min)", fontsize=9, color=INK2)
    a.set_ylabel("AIS ROT (deg/min)", fontsize=9, color=INK2)
    a.grid(True, color=GRID, lw=0.8)
    a.legend(frameon=False, fontsize=8, markerscale=4, loc="upper left")
    _style(a, f"ROT vs heading change ({len(rot_bad)} ships: ROT stuck)")
    fig.tight_layout(w_pad=3)
    fig.savefig(fd / "fig1_kinematic_consistency.png", dpi=150)
    plt.close(fig)

    # 2 map + passages
    fig, a = plt.subplots(figsize=(7.5, 10), facecolor="white")
    ext = [H.x0, H.x0 + H.nx * H.RES, H.y0, H.y0 + H.ny * H.RES]
    unsafe = ((H.d_st < 1) | (H.d_po < 1)).astype(float)
    a.imshow(np.where(unsafe > 0, 1, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=2.2)
    cols = {"train": BLUE, "val": ORANGE, "test": GREEN}
    for pid, t in tab.groupby("passage_id"):
        x, y = F.to_xy(t.lat, t.lon)
        a.plot(x, y, color=cols[t.split.iloc[0]], lw=0.4, alpha=0.5)
    a.plot(E.x, E.y, color=INK, lw=1.2, ls="--")
    for gl in (F.GIRIS_LAT, F.CIKIS_LAT):
        gy = F.to_xy(gl, 29.0)[1]
        a.axhline(gy, color=INK2, lw=0.8, ls=":")
    xs, ys = F.to_xy(tab.lat, tab.lon)
    a.set_xlim(np.nanmin(xs) - 1500, np.nanmax(xs) + 1500)
    a.set_ylim(F.to_xy(F.GIRIS_LAT - 0.01, 29)[1], F.to_xy(F.CIKIS_LAT + 0.01, 29)[1])
    a.set_aspect("equal")
    a.set_xticks([]), a.set_yticks([])
    a.legend([Line2D([], [], color=cols[s]) for s in cols] + [Line2D([], [], color=INK, ls="--"),
              Line2D([], [], color="#8a8a8a", lw=6)],
             [f"{s} ({tab[tab.split == s].passage_id.nunique()})" for s in cols] + ["eksen.csv", "land / depth <= 10 m"],
             frameon=False, fontsize=8, loc="lower right")
    _style(a, "30-s passages by split, gates 41.02 / 41.22 (white blocks: outside map coverage)")
    fig.tight_layout()
    fig.savefig(fd / "fig2_passages_map.png", dpi=150)
    plt.close(fig)

    # 3 lane position along the axis, by size group
    fig, a = plt.subplots(figsize=(12, 4.6), facecolor="white")
    grp = np.where(tab.sinif == "250+", "250+ (finals)", np.where(tab.sinif == "200–250", "200-250", "< 200"))
    t = tab.assign(g=grp, s_km=(tab.s_m / 500).round() * 0.5)
    for gname, col in [("< 200", LIGHT), ("200-250", ORANGE), ("250+ (finals)", BLUE)]:
        q = t[t.g == gname].groupby("s_km").e_m.quantile([.1, .5, .9]).unstack()
        q = q[q.index.notna()]
        a.fill_between(q.index, q[0.1], q[0.9], color=col, alpha=0.25, lw=0)
        a.plot(q.index, q[0.5], color=col if col != LIGHT else "#8a8a8a", lw=1.8, label=f"{gname}: median, p10-p90")
    a.axhline(0, color=INK, lw=0.8)
    a.set_xlabel("s along eksen.csv (km)", fontsize=9, color=INK2)
    a.set_ylabel("e (m), + = starboard", fontsize=9, color=INK2)
    a.grid(True, color=GRID, lw=0.6)
    a.legend(frameon=False, fontsize=8)
    _style(a, "Lane position by ship size: 250+ tankers hold a narrower band than ships < 200 m")
    fig.tight_layout()
    fig.savefig(fd / "fig3_lane_by_size.png", dpi=150)
    plt.close(fig)

    # 4 quality filter
    fig, a = plt.subplots(figsize=(7.5, 5), facecolor="white")
    for ok, col, lab in [(True, BLUE, "egitime_uygun"), (False, ORANGE, "filtered out")]:
        c = cat[cat.egitime_uygun == ok]
        a.scatter(c.en_buyuk_sn.clip(upper=3000), c.bosluk_orani, s=14, color=col, alpha=0.7, lw=0, label=f"{lab} ({len(c)})")
    a.set_xscale("log")
    a.axvline(180, color=INK2, lw=0.8, ls="--")
    a.axhline(10, color=INK2, lw=0.8, ls="--")
    a.text(185, 85, "max gap 180 s", fontsize=8, color=INK2)
    a.text(20, 11.5, "gap share 10 %", fontsize=8, color=INK2)
    a.set_xlabel("largest gap between records (s, log)", fontsize=9, color=INK2)
    a.set_ylabel("share of passage in gaps > 60 s (%)", fontsize=9, color=INK2)
    a.grid(True, color=GRID, lw=0.6)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    _style(a, "Passage quality filter (max gap 180 s, gap share 10 %)")
    fig.tight_layout()
    fig.savefig(fd / "fig4_quality_filter.png", dpi=150)
    plt.close(fig)
    rep.add(f"Figures: {', '.join(sorted(p.name for p in fd.glob('*.png')))}")



# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paket", type=Path, default=Path("."), help="package root (veri/, kod/)")
    ap.add_argument("--ais", default="veri/ais_csv/ais_*.csv", help="glob of ais_[date].csv (all ships)")
    ap.add_argument("--vessels", type=Path, default=Path("veri/vessels.csv"))
    ap.add_argument("--min-length", type=float, default=180.0, help="base rule: tanker length >= this (m)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of the non-test ships for validation")
    ap.add_argument("--senaryolar", type=Path, help="folder with acik_*.json (physics limits, baseline)")
    ap.add_argument("--katalog", type=Path, default=Path("veri/gecis_katalogu.csv"), help="only for checking")
    ap.add_argument("--augment", type=int, default=10, help="copies per train passage (0 = off)")
    ap.add_argument("--genel-anomali", action="store_true", help="criterion 20: anomaly labels on all ships, all days")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=Path("prep_out"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    np.random.seed(args.seed)
    paket, out = args.paket, args.out
    rel = lambda p: p if Path(p).is_absolute() else paket / p
    for sub in ["", "anomalies", "splits", "figures"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    rep = Report()
    rep.h("PACKAGE CODE")
    rep.add(F.paket_kodu(paket / "kod"))

    ais_pat = str(rel(args.ais))
    files = ais_dosyalari(ais_pat)
    if not files:
        sys.exit(f"no ais_[date].csv files match {ais_pat}")
    v = pd.read_csv(rel(args.vessels))

    # 1. base rule -> 2. split -> 3. preprocess each split
    base, st, _ = load_base_rule(files, v, args.min_length, rep)
    st = split_ships(st, args.seed, args.test_frac, args.val_frac, rep, out)
    base["split"] = base.track_id.map(st.split)

    E = F.Eksen(paket / "veri" / "eksen.csv")
    H = F.Harita(paket / "veri", E, cache=paket / "kod" / "harita_raster.npz")
    gunler = AisGunleri(ais_pat)                     # traffic = ALL ships of the same day files (rule 8.4)
    res = {n: preprocess_split(n, base[base.split == n], st, E, H, gunler, rep, out) for n in SPLITS}
    allp = report_splits(res, rep)
    compare_catalog(allp, rel(args.katalog), rep)

    # passage lists (criterion 7)
    cols = ["passage_id", "track_id", "gun", "giris_ts", "cikis_ts", "sure_dk"]
    for n in SPLITS:
        p = res[n]["passages"]
        if len(p):
            p = p.merge(st[["sinif", "length_m", "draft_m", "ship_type"]], left_on="track_id", right_index=True)
            p[p.egitime_uygun.astype(bool)][cols + ["sinif", "length_m", "ship_type"]] \
                .to_csv(out / "splits" / f"{n}_passages.csv", index=False)
        else:                                                     # keep the file, also when empty
            pd.DataFrame(columns=cols + ["sinif", "length_m", "ship_type"]).to_csv(out / "splits" / f"{n}_passages.csv", index=False)
    if len(allp):
        allp[~allp.egitime_uygun][cols + ["split", "en_buyuk_sn", "bosluk_orani", "veri_hatasi"]] \
            .to_csv(out / "splits" / "excluded_passages.csv", index=False)
        allp.to_csv(out / "passages.csv", index=False)

    tab = pd.concat([res[n]["tab"] for n in SPLITS if len(res[n]["tab"])], ignore_index=True)
    if tab.empty:
        rep.save(out / "preprocess_report.txt")
        sys.exit("no quality passage in any split - nothing to resample (more AIS days needed)")

    # 4. train-only fits
    rep.h("4. TRAIN-ONLY FITS (applied to all splits)")
    if (tab.split == "train").any():
        tab = impute(tab, rep)
        tab["ukc_alt_m"] = tab.derinlik_m - tab.draft_m
        tab["e_anomali"] = e_thresholds(tab, out)
        rep.add("e (cross-track) anomaly thresholds p1/p99 per size class and km of s from train -> flagged "
                + ", ".join(f"{n} {tab[tab.split == n].e_anomali.mean()*100:.1f}%" for n in SPLITS if (tab.split == n).any()))
    else:
        rep.add("no train passage -> nothing fitted")

    step7_traffic(tab[tab.split != "test"], rep)
    sres, fizik = scenarios(rel(args.senaryolar), tab, E, rep) if args.senaryolar else (None, None)

    for n in SPLITS:
        tab[tab.split == n].to_csv(out / f"{n}_30s.csv", index=False)
    rep.h("OUTPUT TABLES")
    rep.add(", ".join(f"{n}_30s.csv: {int((tab.split == n).sum())} rows / {tab[tab.split == n].passage_id.nunique()} passages"
                      for n in SPLITS))
    rep.add(f"traffic coverage (trafik_var = 1): {int(tab.drop_duplicates('passage_id').trafik_var.sum())} of "
            f"{tab.passage_id.nunique()} passages (both days of a passage must be in --ais)")

    rep.h("AUGMENTATION (train passages only)")
    if args.augment > 0 and (tab.split == "train").any():
        aug = augment(tab, E, H, args.augment, args.seed, fizik["rota_degisim_max_derece"] if fizik else None, rep)
        aug.to_csv(out / "train_augment_30s.csv.gz", index=False, compression="gzip")
    else:
        rep.add("skipped")

    if args.genel_anomali:
        genel_anomali(ais_pat, out, rep, v)

    if not args.no_plot and (tab.split == "train").any():
        tr = res["train"]
        figures(tr["kin"], tr["cdiff"], tr["rot_bad"], tab, allp, H, E, out, rep)
    rep.save(out / "preprocess_report.txt")


if __name__ == "__main__":
    main()
