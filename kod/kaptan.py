"""
Yapay kaptanın özellikleri ve kararı. EĞİTİMDE VE SİMÜLASYONDA AYNI KOD kullanılır
(model_egit.py da calistir.py de bu dosyadaki ozellikler() fonksiyonunu çağırır).

Durum (her 30 sn): konum, cog, sog + son iki adımın cog/sog'u + önceki adımın e değeri + gemi ölçüleri
                   + girişten önceki 300 sn'nin ortalama hızı (senaryonun gecmis alanı)
Özellikler: eksene göre konum (s, e), eksene göre rota farkı, ilerideki viraj açıları,
            önceki adımlardaki değişimler, gemi boyutları,
            büyük tankerlerin (200 m+) o s noktasındaki medyan yan konumu ve hızı (referans eğri) ve bunlardan fark
Hedef     : bir sonraki adımın Δcog (derece) ve Δsog (kn)
"""
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
ILERI_M = (500, 1000, 2000, 4000)
TEMEL = ["s", "e", "sog", "cog_eksen", "dcog_onceki", "dsog_onceki", "dcog_onceki2", "e_onceki",
         *[f"viraj_{m}" for m in ILERI_M], "kalan_m", "length_m", "beam_m", "draft_m"]
EK = ["sog_gecmis", "sog_gecmis_fark", "e_ref", "sog_ref", "e_ref_fark", "sog_ref_fark"]
OZELLIKLER = TEMEL + EK
REF_ADIM_M = 200.0


def aci_fark(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0


def eksen_yukle():
    from bogaz import Eksen
    for yol in (KOK / "eksen.csv", KOK.parent / "veri" / "eksen.csv"):
        if yol.exists():
            return Eksen(yol)
    raise FileNotFoundError("eksen.csv")


def s_e_parcali(eksen, lat, lon, parca=3000):
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    S, E, H = [], [], []
    for i in range(0, len(lat), parca):
        s, e, h = eksen.s_e(lat[i:i + parca], lon[i:i + parca])
        S.append(s); E.append(e); H.append(h)
    return np.concatenate(S), np.concatenate(E), np.concatenate(H)


def referans_egri(s, e, sog):
    """Eğitim satırlarından (200 m+ gemiler) her 200 m'lik s dilimi için medyan e ve sog; boş dilimler doldurulur."""
    kutu = np.floor(np.asarray(s) / REF_ADIM_M).astype(int)
    d = pd.DataFrame({"k": kutu, "e": e, "sog": sog}).groupby("k").median()
    tum = pd.DataFrame(index=np.arange(0, int(32000 / REF_ADIM_M)))
    d = tum.join(d).interpolate(limit_direction="both")
    d = d.rolling(5, center=True, min_periods=1).mean()          # yumuşat
    return {"e": d.e.values.tolist(), "sog": d.sog.values.tolist()}


def ozellikler(eksen, lat, lon, cog, sog, cog_1, sog_1, cog_2, e_1, length_m, beam_m, draft_m,
               sog_gecmis, ref):
    """Vektörel: her argüman aynı uzunlukta dizi (ya da skaler). _1 = bir önceki adım, _2 = iki önceki."""
    s, e, h = s_e_parcali(eksen, lat, lon)
    n = len(s)
    b = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()   # noqa: E731
    d = {"s": s, "e": e, "sog": b(sog), "cog_eksen": aci_fark(cog, h),
         "dcog_onceki": aci_fark(cog, cog_1), "dsog_onceki": b(sog) - b(sog_1),
         "dcog_onceki2": aci_fark(cog_1, cog_2), "e_onceki": e - b(e_1)}
    s_tab = eksen.s0 + eksen.L / 2
    for m in ILERI_M:
        idx = np.clip(np.searchsorted(s_tab, s + m), 0, len(eksen.yon) - 1)
        d[f"viraj_{m}"] = aci_fark(eksen.yon[idx], h)
    d["kalan_m"] = eksen.uzunluk - s
    d["length_m"], d["beam_m"], d["draft_m"] = b(length_m), b(beam_m), b(draft_m)
    d["sog_gecmis"] = b(sog_gecmis)
    d["sog_gecmis_fark"] = b(sog) - d["sog_gecmis"]
    k = np.clip(np.floor(s / REF_ADIM_M).astype(int), 0, len(ref["e"]) - 1)
    d["e_ref"], d["sog_ref"] = np.asarray(ref["e"])[k], np.asarray(ref["sog"])[k]
    d["e_ref_fark"], d["sog_ref_fark"] = e - d["e_ref"], b(sog) - d["sog_ref"]
    return pd.DataFrame(d), e


def gecmis_hizi(gecmis):
    """Senaryonun gecmis alanından (girişten önceki 300 sn) geçerli kayıtların ortalama SOG'u."""
    g = pd.DataFrame(gecmis)
    v = pd.to_numeric(g.get("sog"), errors="coerce")
    v = v[(v >= 0) & (v < 30)]
    return float(v.mean()) if len(v) else np.nan


class Ortalama:
    """Ensemble: alt modellerin tahminlerinin ağırlıklı ortalaması."""
    def __init__(self, modeller, agirlik):
        self.modeller, self.agirlik = modeller, np.asarray(agirlik, float) / np.sum(agirlik)

    def predict(self, X):
        return sum(w * np.asarray(m.predict(X)).reshape(len(X), 2) for m, w in zip(self.modeller, self.agirlik))


class Model:
    """Kayıtlı modeli yükler; tahmin(X) -> (dcog, dsog)."""

    def __init__(self, yol=None):
        import os
        import joblib
        self.paket = joblib.load(yol or os.environ.get("MODEL_YOL") or KOK / "modeller" / "secilen_model.joblib")
        self.ad = self.paket["ad"]
        self.ozellik = self.paket["ozellikler"]
        self.ref = self.paket.get("ref")
        self.draft_aralik = self.paket.get("draft_aralik", (0, 99))

    def tahmin(self, X):
        y = self.paket["model"].predict(X[self.ozellik].values)
        y = np.asarray(y).reshape(len(X), 2)
        return y[:, 0], y[:, 1]
