"""
CPA/TCPA - Yarışma Kuralları bölüm 8.4'ün birebir uygulaması.

Aynı fonksiyon üç yerde kullanılır (eğitimde ve çalışmada aynı kod):
  - calistir.py   : cpa_<senaryo>.csv dosyası
  - risk / karar  : trafik özellikleri ve güvenlik katmanı
  - görselleştirme: alarmlar ve CPA grafiği
"""
import numpy as np
import pandas as pd

from bogaz import ilerlet

R_DUNYA = 6371008.8
NM = 1852.0
KNOT = 1852.0 / 3600.0
GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0


def trafik_hazirla(trafik):
    """Senaryodaki trafik listesini/DataFrame'ini ts'e göre KARARLI sıralar (aynı ts'de dosya sırası korunur)."""
    tr = pd.DataFrame(trafik).copy()
    tr["_sira"] = np.arange(len(tr))
    return tr.sort_values(["ts", "_sira"], kind="mergesort").reset_index(drop=True)


def son_kayitlar(tr, T, yas_max):
    """Kural 8.4 adım 1-3: geçerli konum, [T-yas_max, T] penceresinde her geminin son kaydı, geçerli hız/rota."""
    t = tr["ts"].values
    w = tr.iloc[np.searchsorted(t, T - yas_max, side="left"): np.searchsorted(t, T, side="right")]
    w = w[(w["lat"].abs() <= 90) & (w["lon"].abs() <= 180)]                      # 1
    w = w.drop_duplicates("track_id", keep="last")                                # 2 (ts sıralı + dosya sırası)
    gecerli = w["sog"].notna() & w["cog"].notna() & (w["sog"] < GECERSIZ_SOG) & (w["cog"] < GECERSIZ_COG)
    return w[gecerli]                                                             # 3


def cpa_tablosu(lat0, lon0, cog0, sog0, T, tr, yas_max=180, yaricap_nm=2.0):
    """
    Tankerin T anındaki durumuna göre 2 nm içindeki gemiler.
    Dönen kolonlar: track_id, cpa_nm, tcpa_sn ve görselleştirme/özellik için ek bilgiler.
    """
    w = son_kayitlar(tr, T, yas_max)
    if w.empty:
        return pd.DataFrame(columns=["track_id", "cpa_nm", "tcpa_sn", "mesafe_m", "x", "y",
                                     "lat", "lon", "sog", "cog", "length_m", "beam_m", "ship_type"])
    sog, cog = w["sog"].values.astype(float), w["cog"].values.astype(float)
    hlat, hlon = ilerlet(w["lat"].values.astype(float), w["lon"].values.astype(float),
                         cog, sog, T - w["ts"].values.astype(float))                # 4
    hlat, hlon = np.asarray(hlat, float), np.asarray(hlon, float)
    # 5: tankerde yerel düzlem
    x = np.radians(hlon - lon0) * R_DUNYA * np.cos(np.radians(lat0))
    y = np.radians(hlat - lat0) * R_DUNYA
    ox, oy = sog0 * KNOT * np.sin(np.radians(cog0)), sog0 * KNOT * np.cos(np.radians(cog0))
    vx = sog * KNOT * np.sin(np.radians(cog)) - ox
    vy = sog * KNOT * np.cos(np.radians(cog)) - oy
    r = np.hypot(x, y)
    # 6
    v2 = vx * vx + vy * vy
    with np.errstate(divide="ignore", invalid="ignore"):
        tcpa = np.where(v2 > 0, -(x * vx + y * vy) / v2, 0.0)
    t_ = np.maximum(0.0, tcpa)
    cpa = np.where(v2 > 0, np.hypot(x + vx * t_, y + vy * t_), r)
    d = pd.DataFrame({
        "track_id": w["track_id"].values.astype("int64"),
        "cpa_nm": cpa / NM, "tcpa_sn": tcpa, "mesafe_m": r, "x": x, "y": y,
        "lat": hlat, "lon": hlon, "sog": sog, "cog": cog,
        "length_m": w.get("length_m", pd.Series(np.nan, index=w.index)).values,
        "beam_m": w.get("beam_m", pd.Series(np.nan, index=w.index)).values,
        "ship_type": w.get("ship_type", pd.Series(np.nan, index=w.index)).values,
    })
    return d[d["mesafe_m"] <= yaricap_nm * NM].reset_index(drop=True)
