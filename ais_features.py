#!/usr/bin/env python3
"""
ais_features.py - shared code for TRAINING (preprocess.py) and the SIMULATION (calistir.py).
Import this one module in both, so every feature is computed by the same function (rules 3 / 8.4).

  Eksen        s, e, yon from veri/eksen.csv (uses the package's kod/bogaz.py when it can be imported)
  ilerlet      move a ship (bogaz.ilerlet if available, else WGS84 geodesic - matches the rules example)
  Harita       grounding check (harita_kontrol.py if available, else the same rule with shapely),
               depth under the ship and distance to unsafe water (land or DRVAL2 <= 10 m) on
               starboard (Anatolian) and port (European) side
  cpa_satirlari  CPA / TCPA exactly as rule 8.4 (also gives the rows of cpa_<id>.csv)
  gecmis_izgara  300-s scenario history (gecmis) -> 30-s steps before step 0
  build_features causal features: row k uses rows <= k only
  iz_metrikleri  the scorer's path / time / speed error (copy of kontrol.py)
  baseline_kaptan the organisers' baseline (rules 11.1) for comparisons
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ADIM_SN = 30
GIRIS_LAT, CIKIS_LAT = 41.02, 41.22
R_DUNYA = 6371008.8
KNOT = 1852.0 / 3600.0
NM = 1852.0
GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0
SOG_FIZIK_MAX = 25.0            # a large ship faster than this is a data error (e.g. a run 74 -> 101 -> 102.2 kn)
MIN_SOG_ACI = 2.0               # below this COG is noise -> COG-based rates NaN
SINUOSITY_STEPS = 10
LOOKAHEAD_M = (300, 750, 1500)
TRAFIK_K = 3
TEHLIKE_DERINLIK_M = 10.0       # DRVAL2 <= 10 m counts as grounding (rules 7)

# columns a model may use: they exist in the simulation (own track lat/lon/sog/cog, scenario ship
# data, traffic so far, map). Heading / ROT of the OWN ship do not exist after step 0.
FEATURES_SIM = (["sog", "cog_sin", "cog_cos", "vx_kn", "vy_kn", "accel_kn_s", "cog_rate_deg_s",
                 "sinuosity_5min", "t_sn", "s_m", "e_m", "heading_error_deg", "e_rate_m_s"]
                + [f"turn_ahead_{L}m_deg" for L in LOOKAHEAD_M]
                + ["derinlik_m", "ukc_alt_m", "mesafe_sancak_m", "mesafe_iskele_m"]
                + ["n_gemi_2nm", "min_cpa_nm", "min_tcpa_sn"]
                + [f"gemi{i}_{f}" for i in range(1, TRAFIK_K + 1)
                   for f in ("mesafe_m", "cpa_nm", "tcpa_sn", "relbrg_deg")]
                + ["length_m", "beam_m", "draft_m"])
TARGETS = ["target_dcog_deg", "target_dsog_kn"]

LAT0, LON0 = 41.10, 29.05        # local plane for internal geometry (not used for CPA)
KX = np.radians(1) * R_DUNYA * np.cos(np.radians(LAT0))
KY = np.radians(1) * R_DUNYA


def to_xy(lat, lon):
    return (np.asarray(lon, float) - LON0) * KX, (np.asarray(lat, float) - LAT0) * KY


def from_xy(x, y):
    return np.asarray(y, float) / KY + LAT0, np.asarray(x, float) / KX + LON0


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def circ_interp(t_new, t, deg):
    r = np.radians(deg)
    return np.degrees(np.arctan2(np.interp(t_new, t, np.sin(r)), np.interp(t_new, t, np.cos(r)))) % 360.0


# ---------------------------------------------------------------- package code (bogaz / harita_kontrol)
_BOGAZ = _HK = None


def paket_kodu(kod_dir):
    """Try to import the organisers' kod/bogaz.py and kod/harita_kontrol.py. Returns a status text."""
    global _BOGAZ, _HK
    if kod_dir and Path(kod_dir).is_dir() and str(kod_dir) not in sys.path:
        sys.path.insert(0, str(kod_dir))
    out = []
    try:
        import bogaz as _b
        _BOGAZ = _b
        out.append("bogaz.py: package version")
    except Exception:
        out.append("bogaz.py: not found -> built-in equivalent")
    try:
        import harita_kontrol as _h
        _HK = _h
        out.append("harita_kontrol.py: package version")
    except Exception:
        out.append("harita_kontrol.py: not found -> built-in equivalent (same rule, shapely)")
    return "; ".join(out)


_GEOD = None


def ilerlet(lat, lon, cog, sog, dt):
    """Move positions by sog (kn) along cog (deg) for dt (s)."""
    if _BOGAZ is not None:
        return _BOGAZ.ilerlet(lat, lon, cog, sog, dt)
    global _GEOD
    if _GEOD is None:
        from pyproj import Geod
        _GEOD = Geod(ellps="WGS84")
    lat, lon, cog, sog, dt = np.broadcast_arrays(*[np.asarray(a, float) for a in (lat, lon, cog, sog, dt)])
    lo, la, _ = _GEOD.fwd(lon.ravel(), lat.ravel(), cog.ravel(), (sog * KNOT * dt).ravel())
    return np.asarray(la).reshape(lat.shape), np.asarray(lo).reshape(lat.shape)


class Eksen:
    """Reference axis. s_e(lat, lon) -> (s_m, e_m, yon_deg); e > 0 = starboard going north."""

    def __init__(self, path):
        a = pd.read_csv(path)
        self.lat, self.lon = a["lat"].to_numpy(float), a["lon"].to_numpy(float)
        self._pkg = _BOGAZ.Eksen(path) if _BOGAZ is not None else None
        x, y = to_xy(self.lat, self.lon)
        self.x, self.y = x, y
        self.s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        self.length = self.s[-1]
        b = np.unwrap(np.arctan2(np.diff(x), np.diff(y)))
        sm = (self.s[:-1] + self.s[1:]) / 2                     # bearing at segment middles
        self._bs, self._bu = sm, b
        if self._pkg is not None:                               # same s and direction as the scorer
            p = self._pkg
            self._bs = p.s0 + p.L / 2
            self._bu = np.unwrap(np.radians(np.asarray(p.yon, float)))
            self.length = float(p.uzunluk)

    def yon_at(self, s):
        return np.degrees(np.interp(s, self._bs, self._bu)) % 360.0

    def x_at_y(self, y):
        return np.interp(y, self.y, self.x)                     # axis is monotonic in latitude

    def _own_s_e(self, lat, lon):
        px, py = to_xy(lat, lon)
        ax, ay, dx, dy = self.x[:-1], self.y[:-1], np.diff(self.x), np.diff(self.y)
        L2 = dx * dx + dy * dy
        n = len(px)
        s, e, yon = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for i in range(0, n, 3000):
            X, Y = px[i:i + 3000, None], py[i:i + 3000, None]
            t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
            qx, qy = ax + t * dx, ay + t * dy
            d2 = (X - qx) ** 2 + (Y - qy) ** 2
            d2 = np.where(np.isfinite(d2), d2, np.inf)
            j = np.argmin(d2, axis=1)
            r = np.arange(len(j))
            s[i:i + 3000] = self.s[j] + t[r, j] * np.sqrt(L2[j])
            vx, vy = X[:, 0] - qx[r, j], Y[:, 0] - qy[r, j]
            e[i:i + 3000] = np.sign(dy[j] * vx - dx[j] * vy) * np.sqrt(d2[r, j])
            yon[i:i + 3000] = np.degrees(np.arctan2(dx[j], dy[j])) % 360
        bad = ~(np.isfinite(px) & np.isfinite(py))
        s[bad] = e[bad] = yon[bad] = np.nan
        return s, e, yon

    def s_e(self, lat, lon):
        lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
        if self._pkg is None:
            return self._own_s_e(lat, lon)
        parts = [self._pkg.s_e(lat[i:i + 3000], lon[i:i + 3000]) for i in range(0, len(lat), 3000)]
        return tuple(np.concatenate([np.atleast_1d(np.asarray(p[k], float)) for p in parts]) for k in range(3))


# ---------------------------------------------------------------- map
class Harita:
    """Unsafe water = LNDARE, or DEPARE with DRVAL2 <= 10 m (rules 7). Rasters at 10 m for fast
    look-ups (depth DRVAL1, distance to unsafe water on each side of the axis); cached in a .npz."""

    RES = 10.0

    def __init__(self, veri_dir, eksen, cache=None):
        self.veri = Path(veri_dir)
        self.eksen = eksen
        self._pkg = _HK.HaritaKontrol(str(self.veri)) if _HK is not None else None
        self._geo = None
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            z = np.load(cache)
            self.x0, self.y0, self.nx, self.ny = (float(z["x0"]), float(z["y0"]), int(z["nx"]), int(z["ny"]))
            dq = z["depth_dm"].astype(np.float32)
            self.depth = np.where(dq < -30000, np.nan, dq / 10.0).astype(np.float32)
            self.d_st, self.d_po = z["d_st"].astype(np.float32), z["d_po"].astype(np.float32)
        else:
            self._rasterise()
            if cache:                                   # compact: depth in dm (int16), distances in m (uint16)
                dq = np.where(np.isnan(self.depth), -32768, np.round(self.depth * 10)).astype(np.int16)
                np.savez_compressed(cache, x0=self.x0, y0=self.y0, nx=self.nx, ny=self.ny, depth_dm=dq,
                                    d_st=np.minimum(self.d_st, 65535).astype(np.uint16),
                                    d_po=np.minimum(self.d_po, 65535).astype(np.uint16))

    def _load_geo(self):
        if self._geo is not None:
            return self._geo
        import shapely
        from shapely.geometry import shape
        g = json.loads((self.veri / "statik_harita.geojson").read_text(encoding="utf-8"))
        unsafe, depare = [], []
        for f in g["features"]:
            p, geom = f["properties"], shape(f["geometry"])
            if geom.geom_type not in ("Polygon", "MultiPolygon"):   # harita_kontrol.py uses polygons only
                continue
            if p.get("nesne") == "LNDARE":
                unsafe.append(geom)
            elif p.get("nesne") == "DEPARE":
                d2 = p.get("DRVAL2")
                if d2 is not None and d2 <= TEHLIKE_DERINLIK_M:
                    unsafe.append(geom)
                depare.append((p.get("DRVAL1"), p.get("DRVAL2"), geom))
        cov = shape(json.loads((self.veri / "harita_kapsami.geojson").read_text(encoding="utf-8"))
                    ["features"][0]["geometry"])
        u = shapely.union_all(unsafe)
        shapely.prepare(u)
        shapely.prepare(cov)
        self._geo = (u, cov, depare, unsafe)
        return self._geo

    def _rasterise(self):
        from PIL import Image, ImageDraw
        from scipy.ndimage import distance_transform_edt
        u, cov, depare, unsafe = self._load_geo()
        lo0, la0, lo1, la1 = cov.bounds
        x0, y0 = to_xy(la0, lo0)
        x1, y1 = to_xy(la1, lo1)
        self.x0, self.y0 = float(x0) - 200, float(y0) - 200
        self.nx = int((x1 - x0 + 400) / self.RES) + 1
        self.ny = int((y1 - y0 + 400) / self.RES) + 1

        def pix(coords):
            c = np.asarray(coords)
            x, y = to_xy(c[:, 1], c[:, 0])
            return list(zip((x - self.x0) / self.RES, (y - self.y0) / self.RES))

        def poly_mask(geom):
            im = Image.new("1", (self.nx, self.ny), 0)
            dr = ImageDraw.Draw(im)
            polys = geom.geoms if hasattr(geom, "geoms") else [geom]
            for p in polys:
                if p.geom_type == "Polygon":
                    dr.polygon(pix(p.exterior.coords), fill=1)
                    for h in p.interiors:
                        dr.polygon(pix(h.coords), fill=0)
                elif p.geom_type == "LineString":
                    dr.line(pix(p.coords), fill=1, width=1)
                elif p.geom_type == "Point":
                    dr.point(pix(p.coords), fill=1)
            return np.array(im, dtype=bool)

        depth = np.full((self.ny, self.nx), np.nan, np.float32)
        for d1, d2, g in sorted(depare, key=lambda t: -(t[0] or 0)):
            depth[poly_mask(g)] = d1 if d1 is not None else np.nan
        bad = np.zeros((self.ny, self.nx), bool)
        for g in unsafe:
            bad |= poly_mask(g)
        land = np.zeros_like(bad)
        # distance to unsafe water on each side of the axis (east = Anatolian = starboard going north)
        yy = self.y0 + (np.arange(self.ny) + 0.5) * self.RES
        xx = self.x0 + (np.arange(self.nx) + 0.5) * self.RES
        east = xx[None, :] > self.eksen.x_at_y(yy)[:, None]
        self.d_st = (distance_transform_edt(~(bad & east)) * self.RES).astype(np.float32)
        self.d_po = (distance_transform_edt(~(bad & ~east)) * self.RES).astype(np.float32)
        self.depth = depth
        del land

    def _idx(self, lat, lon):
        x, y = to_xy(lat, lon)
        fin = np.isfinite(x) & np.isfinite(y)
        i = np.floor(np.where(fin, (y - self.y0) / self.RES, -1)).astype(int)
        j = np.floor(np.where(fin, (x - self.x0) / self.RES, -1)).astype(int)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx) & fin
        return np.clip(i, 0, self.ny - 1), np.clip(j, 0, self.nx - 1), ok

    def ornekle(self, lat, lon):
        """Depth (DRVAL1, m), distance to unsafe water to starboard / port (m) at each point."""
        i, j, ok = self._idx(np.asarray(lat, float), np.asarray(lon, float))
        f = lambda a: np.where(ok, a[i, j], np.nan)
        return f(self.depth), f(self.d_st), f(self.d_po)

    def adim_kontrol(self, lat, lon):
        """Per step k = 1..n-1: segment (k-1 -> k) touches unsafe water / leaves the map coverage."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        if self._pkg is not None:
            return self._pkg.adim_kontrol(lat, lon)
        import shapely
        u, cov, _, _ = self._load_geo()
        segs = shapely.linestrings(np.stack([np.c_[lon[:-1], lat[:-1]], np.c_[lon[1:], lat[1:]]], axis=1))
        return {"karaya_oturma": np.asarray(shapely.intersects(u, segs)),      # same as harita_kontrol.py
                "kapsam_disi": np.asarray(~shapely.covers(cov, segs))}


# ---------------------------------------------------------------- CPA / TCPA (rule 8.4)
def trafik_hazirla(tr):
    """Same preparation as kontrol.py: numeric, valid positions, stable sort by ts (file order kept)."""
    tr = tr[["ts", "track_id", "lat", "lon", "sog", "cog"]].apply(pd.to_numeric, errors="coerce")
    tr = tr.dropna(subset=["ts", "track_id", "lat", "lon"])
    tr = tr[(tr["lat"].abs() <= 90) & (tr["lon"].abs() <= 180)]
    return tr.sort_values("ts", kind="mergesort").reset_index(drop=True)


def cpa_satirlari(T, lat0, lon0, sog0, cog0, tr, yaricap_nm=2.0, yas_max_sn=180, own_id=None):
    """Rule 8.4 for one step. tr = trafik_hazirla(...) output. Returns ts, track_id, cpa_nm, tcpa_sn,
    mesafe_m, relbrg_deg for every ship within yaricap_nm. Uses only records with ts <= T."""
    t = tr["ts"].to_numpy()
    w = tr.iloc[np.searchsorted(t, T - yas_max_sn, side="left"): np.searchsorted(t, T, side="right")]
    w = w.drop_duplicates("track_id", keep="last")
    if own_id is not None:
        w = w[w["track_id"] != own_id]
    w = w[w["sog"].notna() & w["cog"].notna() & (w["sog"] < GECERSIZ_SOG) & (w["cog"] < GECERSIZ_COG)]
    cols = ["ts", "track_id", "cpa_nm", "tcpa_sn", "mesafe_m", "relbrg_deg"]
    if w.empty:
        return pd.DataFrame(columns=cols)
    hlat, hlon = ilerlet(w["lat"].to_numpy(), w["lon"].to_numpy(), w["cog"].to_numpy(),
                         w["sog"].to_numpy(), T - w["ts"].to_numpy())
    rx = np.radians(np.asarray(hlon, float) - lon0) * R_DUNYA * np.cos(np.radians(lat0))
    ry = np.radians(np.asarray(hlat, float) - lat0) * R_DUNYA
    co, ct = np.radians(cog0), np.radians(w["cog"].to_numpy())
    vx = w["sog"].to_numpy() * KNOT * np.sin(ct) - sog0 * KNOT * np.sin(co)
    vy = w["sog"].to_numpy() * KNOT * np.cos(ct) - sog0 * KNOT * np.cos(co)
    r = np.hypot(rx, ry)
    keep = r <= yaricap_nm * NM
    rx, ry, vx, vy, r = rx[keep], ry[keep], vx[keep], vy[keep], r[keep]
    v2 = vx * vx + vy * vy
    tcpa = np.where(v2 > 0, -(rx * vx + ry * vy) / np.where(v2 > 0, v2, 1), 0.0)
    tc = np.maximum(0, tcpa)
    cpa = np.hypot(rx + vx * tc, ry + vy * tc)
    return pd.DataFrame({"ts": T, "track_id": w["track_id"].to_numpy()[keep].astype("int64"),
                         "cpa_nm": cpa / NM, "tcpa_sn": tcpa, "mesafe_m": r,
                         "relbrg_deg": wrap180(np.degrees(np.arctan2(rx, ry)) - cog0)})


def trafik_ozellikleri(steps, tr, own_id=None, yaricap_nm=2.0, yas_max_sn=180, k=TRAFIK_K):
    """Per step: n ships within 2 nm, the most dangerous closing ship (min CPA with TCPA > 0), and the
    k nearest ships. steps: ts, lat, lon, sog, cog."""
    rows = []
    cols = ["n_gemi_2nm", "min_cpa_nm", "min_tcpa_sn"] + [f"gemi{i}_{f}" for i in range(1, k + 1)
                                                            for f in ("mesafe_m", "cpa_nm", "tcpa_sn", "relbrg_deg")]
    for T, la, lo, sg, cg in steps[["ts", "lat", "lon", "sog", "cog"]].itertuples(index=False):
        c = cpa_satirlari(T, la, lo, sg, cg, tr, yaricap_nm, yas_max_sn, own_id)
        r = dict.fromkeys(cols, np.nan)
        r["n_gemi_2nm"] = len(c)
        if len(c):
            cl = c[c.tcpa_sn > 0]
            if len(cl):
                m = cl.loc[cl.cpa_nm.idxmin()]
                r["min_cpa_nm"], r["min_tcpa_sn"] = m.cpa_nm, m.tcpa_sn
            for i, q in enumerate(c.sort_values("mesafe_m").head(k).itertuples(), 1):
                r[f"gemi{i}_mesafe_m"], r[f"gemi{i}_cpa_nm"] = q.mesafe_m, q.cpa_nm
                r[f"gemi{i}_tcpa_sn"], r[f"gemi{i}_relbrg_deg"] = q.tcpa_sn, q.relbrg_deg
        rows.append(r)
    return pd.DataFrame(rows, index=steps.index)


# ---------------------------------------------------------------- history + features
def gecmis_izgara(raw, t0, n=SINUOSITY_STEPS):
    """Raw AIS rows before t0 (scenario 'gecmis' or the on_gozlem phase) -> 30-s steps t0-30n .. t0-30.
    Linear position / SOG, circular COG, no extrapolation (NaN where the history does not reach)."""
    raw = raw.dropna(subset=["lat", "lon"]).sort_values("ts")
    raw = raw[raw.ts < t0].copy()
    raw.loc[raw.sog > SOG_FIZIK_MAX, "sog"] = np.nan             # impossible speed -> empty, keep the position
    grid = t0 - ADIM_SN * np.arange(n, 0, -1)
    out = pd.DataFrame({"ts": grid.astype(float), "adim": -np.arange(n, 0, -1)})
    if len(raw) < 2:
        for c in ["lat", "lon", "sog", "cog"]:
            out[c] = np.nan
        return out
    t = raw.ts.to_numpy(float)
    inside = (grid >= t[0]) & (grid <= t[-1])
    for c in ["lat", "lon", "sog"]:
        ok = raw[c].notna().to_numpy()
        out[c] = np.where(inside, np.interp(grid, t[ok], raw[c].to_numpy()[ok]), np.nan)
    ok = raw.cog.notna().to_numpy() & (raw.cog < GECERSIZ_COG).to_numpy()
    out["cog"] = np.where(inside, circ_interp(grid, t[ok], raw.cog.to_numpy()[ok]), np.nan)
    return out


def build_features(d, t0, eksen, harita=None, trafik=None, own_id=None, draft=None):
    """d: one ship's 30-s rows [ts, lat, lon, sog, cog] incl. history rows before t0, oldest first.
    Returns d + features; row k uses rows <= k only. In the simulation call it on
    gecmis_izgara(...) + own track so far and use the last row."""
    d = d.reset_index(drop=True).copy()
    sog, cog = d["sog"], d["cog"]
    moving = sog >= MIN_SOG_ACI
    d["t_sn"] = d["ts"] - t0
    d["cog_sin"], d["cog_cos"] = np.sin(np.radians(cog)), np.cos(np.radians(cog))
    d["vx_kn"], d["vy_kn"] = sog * d["cog_sin"], sog * d["cog_cos"]
    dt = d["ts"].diff()
    d["accel_kn_s"] = sog.diff() / dt
    d["cog_rate_deg_s"] = np.where(moving & moving.shift(1, fill_value=False),
                                   wrap180(cog - cog.shift()) / dt, np.nan)
    x, y = to_xy(d["lat"], d["lon"])
    step = np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))
    path = pd.Series(step).rolling(SINUOSITY_STEPS, min_periods=SINUOSITY_STEPS).sum().to_numpy()
    xs, ys = pd.Series(x).shift(SINUOSITY_STEPS).to_numpy(), pd.Series(y).shift(SINUOSITY_STEPS).to_numpy()
    chord = np.hypot(x - xs, y - ys)
    d["sinuosity_5min"] = path / np.where(chord > 1, chord, np.nan)

    s, e, yon = eksen.s_e(d["lat"].to_numpy(), d["lon"].to_numpy())
    d["s_m"], d["e_m"], d["eksen_yon_deg"] = s, e, yon
    d["heading_error_deg"] = wrap180(cog - yon)
    d["e_rate_m_s"] = pd.Series(e).diff().to_numpy() / dt
    for L in LOOKAHEAD_M:
        d[f"turn_ahead_{L}m_deg"] = wrap180(eksen.yon_at(np.minimum(s + L, eksen.length)) - eksen.yon_at(s))

    if harita is not None:
        dep, dst, dpo = harita.ornekle(d["lat"], d["lon"])
        d["derinlik_m"], d["mesafe_sancak_m"], d["mesafe_iskele_m"] = dep, dst, dpo
        d["ukc_alt_m"] = dep - (draft if draft is not None and np.isfinite(draft) else np.nan)
    if trafik is not None:
        tf = trafik_ozellikleri(d, trafik, own_id=own_id)
        d = pd.concat([d, tf], axis=1)
    return d


def add_targets(d):
    d = d.copy()
    d["target_dcog_deg"] = wrap180(d["cog"].shift(-1) - d["cog"])
    d["target_dsog_kn"] = d["sog"].shift(-1) - d["sog"]
    return d


# ---------------------------------------------------------------- model input (training AND calistir.py)
UZAK_M, UZAK_NM, UZAK_TCPA_SN = 2 * NM, 2.0, 1800.0      # "no ship" = at the 2 nm edge, no closing


def model_girdisi(df):
    """Features -> model matrix without gaps. Use the SAME call in training and in calistir.py.
    Empty traffic = no ship (filled as far away + 0/1 flag), short history = straight path."""
    X = pd.DataFrame(index=df.index)
    for c in FEATURES_SIM:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    X["n_gemi_2nm"] = X["n_gemi_2nm"].fillna(0)
    X["kapanan_gemi_var"] = X["min_cpa_nm"].notna().astype(float)
    X["min_cpa_nm"] = X["min_cpa_nm"].fillna(UZAK_NM)
    X["min_tcpa_sn"] = X["min_tcpa_sn"].fillna(UZAK_TCPA_SN)
    for i in range(1, TRAFIK_K + 1):
        X[f"gemi{i}_var"] = X[f"gemi{i}_mesafe_m"].notna().astype(float)
        X[f"gemi{i}_mesafe_m"] = X[f"gemi{i}_mesafe_m"].fillna(UZAK_M)
        X[f"gemi{i}_cpa_nm"] = X[f"gemi{i}_cpa_nm"].fillna(UZAK_NM)
        X[f"gemi{i}_tcpa_sn"] = X[f"gemi{i}_tcpa_sn"].fillna(UZAK_TCPA_SN)
        X[f"gemi{i}_relbrg_deg"] = X[f"gemi{i}_relbrg_deg"].fillna(0.0)
    X["sinuosity_5min"] = X["sinuosity_5min"].fillna(1.0)
    for c in ["accel_kn_s", "cog_rate_deg_s", "e_rate_m_s"]:
        X[c] = X[c].fillna(0.0)                      # no previous step -> no change
    # anything else (e.g. a point outside the map raster): fixed values, so one row in calistir.py is filled
    # exactly like the training table (no medians that depend on the batch)
    sabit = {"derinlik_m": 20.0, "ukc_alt_m": 0.0, "mesafe_sancak_m": 500.0, "mesafe_iskele_m": 500.0}
    for c in X:
        if X[c].isna().any():
            X[c] = X[c].fillna(sabit.get(c, 0.0))
    return X


def egitim_verisi(df):
    """Training rows: drop steps without a target (last step of a passage). Returns X, y, sample_weight."""
    d = df.dropna(subset=TARGETS)
    w = d["sample_weight"] if "sample_weight" in d else pd.Series(1.0, index=d.index)
    return model_girdisi(d), d[TARGETS], w


# ---------------------------------------------------------------- simulation helpers (calistir.py)
def senaryo_hazirla(s):
    """Scenario dict -> (gecmis 30-s history, prepared traffic). Call once per scenario."""
    t0 = float(s["t0_ts"])
    g = pd.DataFrame(s.get("gecmis", []))
    if len(g):
        for c in ["lat", "lon", "sog", "cog"]:
            g[c] = pd.to_numeric(g[c], errors="coerce")
        g.loc[(g.lat.abs() > 90) | (g.lon.abs() > 180), ["lat", "lon"]] = np.nan
        g.loc[g.cog >= GECERSIZ_COG, "cog"] = np.nan
        hist = gecmis_izgara(g, t0)
    else:
        hist = gecmis_izgara(pd.DataFrame(columns=["ts", "lat", "lon", "sog", "cog"]), t0)
    return hist, trafik_hazirla(pd.DataFrame(s["trafik"]))


def adim_ozellikleri(s, iz, hist, trafik, eksen, harita=None, draft_aralik=None):
    """Features of the LAST row of the own track iz [ts, lat, lon, sog, cog] (steps 0..k), using only
    traffic with ts <= T (cpa_satirlari slices by T). Same code as the training table."""
    g = s["gemi"]
    draft = g.get("draft_m")
    if draft_aralik is not None and draft is not None:
        draft = float(np.clip(draft, *draft_aralik))
    d = pd.concat([hist, iz[["ts", "lat", "lon", "sog", "cog"]].assign(adim=np.arange(len(iz)))],
                  ignore_index=True).tail(SINUOSITY_STEPS + 2)
    f = build_features(d, float(s["t0_ts"]), eksen, harita=harita, draft=draft)
    last = f.iloc[[-1]].copy()
    T = float(last.ts.iloc[0])
    cr = s.get("cpa_kontrol", {})
    tf = trafik_ozellikleri(last, trafik, yaricap_nm=cr.get("yaricap_nm", 2.0),
                            yas_max_sn=cr.get("kayit_yasi_max_sn", 180))
    last = pd.concat([last, tf], axis=1)
    last["length_m"], last["beam_m"], last["draft_m"] = g.get("length_m"), g.get("beam_m"), draft
    return last


def cpa_dosyasi(s, iz, trafik):
    """All rows of cpa_<id>.csv for the finished track (every step, every ship within 2 nm)."""
    cr = s.get("cpa_kontrol", {})
    parts = [cpa_satirlari(T, la, lo, sg, cg, trafik, cr.get("yaricap_nm", 2.0), cr.get("kayit_yasi_max_sn", 180))
             for T, la, lo, sg, cg in iz[["ts", "lat", "lon", "sog", "cog"]].itertuples(index=False)]
    c = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(c):
        c["ts"] = c["ts"].round().astype("int64")
    return c[["ts", "track_id", "cpa_nm", "tcpa_sn"]] if len(c) else pd.DataFrame(columns=["ts", "track_id", "cpa_nm", "tcpa_sn"])


# ---------------------------------------------------------------- scorer metric + baseline
def _profil(df, eksen):
    df = df.sort_values("ts")
    s, e, _ = eksen.s_e(df["lat"].values, df["lon"].values)
    s = np.maximum.accumulate(s)
    ilk = np.r_[True, np.diff(s) > 0]
    return (s[ilk], e[ilk], df["ts"].values[ilk].astype(float),
            pd.to_numeric(df["sog"], errors="coerce").values[ilk].astype(float))


def iz_metrikleri(iz, gercek, eksen, izgara_m=100.0):
    """Copy of kontrol.py: path (m), time (s), speed (kn) error every 100 m along the axis."""
    gercek = gercek[(gercek["lat"].abs() <= 90) & (gercek["lon"].abs() <= 180)]
    s1, e1, t1, v1 = _profil(iz, eksen)
    s2, e2, t2, v2 = _profil(gercek, eksen)
    lo = np.ceil(max(s1[0], s2[0]) / izgara_m) * izgara_m
    hi = min(s1[-1], s2[-1])
    g = np.arange(lo, hi + 1e-9, izgara_m)
    if len(g) < 2:
        raise ValueError("no common path")

    def hiz(s, v):
        ok = np.isfinite(v) & (v >= 0) & (v < GECERSIZ_SOG)
        return np.interp(g, s[ok], v[ok])

    return {"yol_hatasi_m": float(np.mean(np.abs(np.interp(g, s1, e1) - np.interp(g, s2, e2)))),
            "zaman_hatasi_sn": float(np.mean(np.abs(np.interp(g, s1, t1) - np.interp(g, s2, t2)))),
            "hiz_hatasi_kn": float(np.mean(np.abs(hiz(s1, v1) - hiz(s2, v2)))),
            "karsilastirilan_km": float((g[-1] - g[0]) / 1000)}


def baseline_kaptan(baslangic, fizik, eksen, t0=None, cikis=CIKIS_LAT, max_sure=12000, hedef_kn=9.1):
    """Rules 11.1 baseline: speed towards 9.1 kn, course = axis direction turned towards the axis by
    arctan(e / 300 m), traffic ignored, physics limits respected."""
    rmax, hmax = fizik["rota_degisim_max_derece"], fizik["hiz_degisim_max_kn"]
    smin, smax = fizik["sog_min_kn"], fizik["sog_max_kn"]
    t0 = baslangic["ts"] if t0 is None else t0
    la, lo, sg, cg = baslangic["lat"], baslangic["lon"], baslangic["sog"], baslangic["cog"]
    rows = [(0, t0, la, lo, cg, sg)]
    k = 0
    while la < cikis and ADIM_SN * (k + 1) <= max_sure:
        s, e, yon = eksen.s_e([la], [lo])
        hedef = (yon[0] - np.degrees(np.arctan(e[0] / 300.0))) % 360
        cg = (cg + np.clip(wrap180(hedef - cg), -rmax, rmax)) % 360
        sg = float(np.clip(sg + np.clip(hedef_kn - sg, -hmax, hmax), smin, smax))
        la, lo = ilerlet(np.array([la]), np.array([lo]), np.array([cg]), np.array([sg]), ADIM_SN)
        la, lo = float(np.ravel(la)[0]), float(np.ravel(lo)[0])
        k += 1
        rows.append((k, t0 + ADIM_SN * k, la, lo, cg, sg))
    return pd.DataFrame(rows, columns=["t", "ts", "lat", "lon", "cog", "sog"])
