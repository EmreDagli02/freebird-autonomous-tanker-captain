"""
Görselleştirme verisi: senaryo + iz (+ gerçek iz) -> gorunum/veri_<senaryo>.js

    python gorsel/gorsel_veri.py finaller/final_01.json cikti

Harita, kendi gemimiz, her adımda çevredeki trafik (CPA tanımındaki gibi o ana taşınmış konum),
CPA/TCPA ve risk skoru tek bir JS dosyasına yazılır; gorunum/index.html bunu okur (internetsiz çalışır).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, box

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "kod"))
from bogaz import Eksen                         # noqa: E402
from cpa import cpa_tablosu, trafik_hazirla      # noqa: E402
import risk                                      # noqa: E402

R = 6371008.8
LAT0, LON0 = 41.10, 29.05                       # yerel düzlemin orijini
GORUS_NM = 3.0                                   # görünümde gösterilecek trafik yarıçapı
KAPSAM = box(28.96, 40.99, 29.17, 41.245)


def xy(lat, lon):
    x = np.radians(np.asarray(lon, float) - LON0) * R * np.cos(np.radians(LAT0))
    y = np.radians(np.asarray(lat, float) - LAT0) * R
    return x, y


def transform(_, g):
    return shapely.transform(g, lambda c: np.column_stack(xy(c[:, 1], c[:, 0])))


_m = None


def harita_yukle():
    h = json.loads((KOK / "veri" / "statik_harita.geojson").read_text(encoding="utf-8"))
    kara, sig, kopru, tss = [], [], [], []
    for f in h["features"]:
        g, p = shape(f["geometry"]), f["properties"]
        n = p.get("nesne")
        if not g.intersects(KAPSAM):
            continue
        g = g.intersection(KAPSAM)
        if n == "LNDARE" and g.geom_type in ("Polygon", "MultiPolygon"):
            kara.append(g)
        elif n == "DEPARE" and g.geom_type in ("Polygon", "MultiPolygon") and p.get("DRVAL2") is not None \
                and float(p["DRVAL2"]) <= 10:
            sig.append(g)
        elif n == "BRIDGE":
            kopru.append(g)
        elif n in ("TSELNE", "TSSBND"):
            tss.append(g)
    kara_m = transform(_m, shapely.union_all(kara)).simplify(6)
    sig_m = transform(_m, shapely.union_all(sig)).simplify(6)
    yasak = shapely.union_all([kara_m, sig_m])
    shapely.prepare(yasak)
    return kara_m, sig_m, [transform(_m, k) for k in kopru], [transform(_m, t) for t in tss], yasak


def poligonlar(g):
    out = []
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon" or p.area < 400:
            continue
        out.append({"d": [[round(a, 1), round(b, 1)] for a, b in p.exterior.coords],
                    "i": [[[round(a, 1), round(b, 1)] for a, b in r.coords] for r in p.interiors]})
    return out


def cizgiler(gs):
    out = []
    for g in gs:
        for c in getattr(g, "geoms", [g]):
            if c.geom_type == "Polygon":
                c = c.exterior
            if c.geom_type in ("LineString", "LinearRing"):
                out.append([[round(a, 1), round(b, 1)] for a, b in c.coords])
    return out


def main():
    senaryo, cikti = Path(sys.argv[1]), Path(sys.argv[2])
    s = json.loads(senaryo.read_text(encoding="utf-8"))
    sid = s["senaryo_id"]
    iz = pd.read_csv(cikti / f"iz_{sid}.csv")
    gecti = np.flatnonzero(iz["lat"].values >= s["bitis"]["cikis_enlemi"])
    if len(gecti):
        iz = iz.iloc[: gecti[0] + 1]
    tr = trafik_hazirla(s["trafik"])
    k = s["cpa_kontrol"]

    kara, sig, kopru, tss, yasak = harita_yukle()
    ex, ey = xy(*pd.read_csv(KOK / "veri" / "eksen.csv")[["lat", "lon"]].values.T)
    eksen = Eksen(KOK / "veri" / "eksen.csv")
    S, E, _ = eksen.s_e(iz["lat"].values, iz["lon"].values)

    ix, iy = xy(iz["lat"].values, iz["lon"].values)
    sig_mesafe = shapely.distance(yasak, shapely.points(ix, iy))

    adimlar = []
    for i, r in enumerate(iz.itertuples(index=False)):
        T = r.ts
        tr_simdi = tr[tr["ts"] <= T]                                     # ileriye bakmak yok
        c = cpa_tablosu(r.lat, r.lon, r.cog, r.sog, T, tr_simdi,
                        yas_max=k["kayit_yasi_max_sn"], yaricap_nm=GORUS_NM)
        gx, gy = xy(c["lat"].values, c["lon"].values)
        icerde = c["mesafe_m"].values <= k["yaricap_nm"] * 1852.0
        gr = risk.gemi_riskleri(c["cpa_nm"], c["tcpa_sn"], c["mesafe_m"], c["length_m"])
        gr = np.where(icerde, gr, 0.0)
        skor, carp, kar = risk.toplam_risk(gr, sig_mesafe[i])
        # gövdeye mesafe (görüntü için): trafik noktasının bizim gövde dikdörtgenimize (L x B) uzaklığı
        yon = np.radians(r.cog)
        dx_, dy_ = gx - ix[i], gy - iy[i]
        ileri = dx_ * np.sin(yon) + dy_ * np.cos(yon); yan = dx_ * np.cos(yon) - dy_ * np.sin(yon)
        Lg, Bg = s["gemi"]["length_m"], s["gemi"]["beam_m"]
        govde = np.hypot(np.clip(np.abs(ileri) - Lg / 2, 0, None), np.clip(np.abs(yan) - Bg / 2, 0, None))
        # AIS sıçraması: geminin son iki kaydı arasındaki ima edilen hız > 25 kn ya da bildirdiği hızın 3 katı + 5 kn
        sicrama = {}
        w = tr_simdi[(tr_simdi.ts >= T - 180) & tr_simdi.track_id.isin(c.track_id)]
        for tid, gg in w.groupby("track_id"):
            gg = gg.drop_duplicates("ts", keep="last").tail(2)
            if len(gg) == 2 and gg.ts.iloc[1] > gg.ts.iloc[0]:
                m_ = np.hypot(*xy(gg.lat.values, gg.lon.values)) if False else np.hypot(
                    *(np.diff(np.array(xy(gg.lat.values, gg.lon.values)), axis=1).ravel()))
                v = m_ / (gg.ts.iloc[1] - gg.ts.iloc[0]) / 0.5144
                sicrama[tid] = bool(v > 25 or v > 3 * max(gg.sog.iloc[1], gg.sog.iloc[0]) + 5)
        gemiler = []
        for j, g in enumerate(c.itertuples(index=False)):
            gemiler.append([int(g.track_id), round(float(gx[j]), 1), round(float(gy[j]), 1),
                            round(float(g.cog), 1), round(float(g.sog), 1),
                            None if pd.isna(g.length_m) else float(g.length_m),
                            None if pd.isna(g.beam_m) else float(g.beam_m),
                            None if pd.isna(g.ship_type) else int(g.ship_type),
                            round(float(g.cpa_nm), 3), round(float(g.tcpa_sn), 1),
                            int(icerde[j]), round(float(gr[j]), 3), round(float(govde[j]), 1),
                            int(sicrama.get(int(g.track_id), False))])
        adimlar.append({
            "t": int(r.t), "ts": float(T), "x": round(float(ix[i]), 1), "y": round(float(iy[i]), 1),
            "cog": float(r.cog), "sog": float(r.sog), "lat": float(r.lat), "lon": float(r.lon),
            "s": round(float(S[i]), 1), "e": round(float(E[i]), 1),
            "sig_m": round(float(sig_mesafe[i]), 1),
            "risk": round(skor, 1), "risk_carpisma": round(carp, 3), "risk_kara": round(kar, 3),
            "seviye": risk.seviye(skor), "gemiler": gemiler,
        })

    veri = {
        "senaryo_id": sid, "t0_ts": s["t0_ts"], "adim_sn": s["adim_sn"], "gemi": s["gemi"],
        "esik": {"alarm": risk.ALARM, "uyari": risk.UYARI},
        "harita": {"kara": poligonlar(kara), "sig": poligonlar(sig), "kopru": cizgiler(kopru),
                   "tss": cizgiler(tss),
                   "eksen": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(ex, ey)]},
        "adimlar": adimlar,
    }
    if "gercek_iz" in s:
        g = pd.DataFrame(s["gercek_iz"])
        g = g[(g["lat"].abs() <= 90) & (g["lon"].abs() <= 180)]
        gx, gy = xy(g["lat"].values, g["lon"].values)
        veri["gercek_iz"] = [[round(float(a), 1), round(float(b), 1), float(t - s["t0_ts"])]
                             for a, b, t in zip(gx, gy, g["ts"].values)]

    hedef = KOK / "gorsel" / "gorunum" / f"veri_{sid}.js"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text("window.SENARYO_VERISI = " + json.dumps(veri, ensure_ascii=False, separators=(",", ":")) + ";\n",
                     encoding="utf-8")
    print(f"{hedef}  ({hedef.stat().st_size / 1e6:.1f} MB, {len(adimlar)} adım, "
          f"max risk {max(a['risk'] for a in adimlar):.0f})")


if __name__ == "__main__":
    main()
