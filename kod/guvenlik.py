"""
Güvenlik katmanı (kurallar madde 3: "karaya oturmayı ve çarpışmayı önlemek için kural eklenebilir,
kararın asıl kaynağı yine model olmalıdır").

Her adımda:
  1. Modelin kararı (rota, hız) önümüzdeki UFUK_SN boyunca sabit tutulursa ne olur, bakılır:
       - trafik: her geminin son kaydı (CPA tanımındaki gibi) alınır; hızı/rotası son 2 dk'daki konum
         değişiminden hesaplanır (bazı gemiler hatalı COG bildiriyor) ve ±DONUS derece dönebilir varsayılır
       - gerekli mesafe zamanla büyür (tahmin belirsizliği); ya da önümüzdeki KARA_ADIM adımda sığ suya değme
  2. Tehlike yoksa modelin kararı AYNEN kullanılır (adımların büyük çoğunluğu).
  3. Tehlike varsa modelin kararı etrafında aday kararlar denenir: rota ±5/±10/±max derece (yana açılma),
     hız model ±0.8 kn. Maliyet = çarpışma cezası + sığ su değme/yaklaşma cezası + modelden sapma.
     Yavaşlamaya ek ceza: arkadan gelen gemide yavaşlamak işe yaramaz (organizatör notu).
"""
import json
import os
from pathlib import Path

import numpy as np
import shapely

from bogaz import ilerlet
from cpa import cpa_tablosu

# ayar araması (guvenlik_ayar_ara.py) sonucu varsa onu kullan; ortam değişkenleri önceliklidir
_AYAR_DOSYA = Path(__file__).resolve().parent / "guvenlik_ayar.json"
if os.environ.get("GUV_AYAR_DOSYASI") != "yok" and _AYAR_DOSYA.exists():
    for _k, _v in json.loads(_AYAR_DOSYA.read_text(encoding="utf-8")).items():
        if _k.startswith("GUV_"):
            os.environ.setdefault(_k, str(_v))

KNOT = 1852.0 / 3600.0
R_DUNYA = 6371008.8
UFUK_SN = float(os.environ.get("GUV_UFUK", 150.0))
ORNEK_SN = 10.0
GUVENLI_M = float(os.environ.get("GUV_M", 100.0))         # puanlamadaki çarpışma sınırı 50 m; trafik tahmini belirsiz olduğu için pay
DONUS = float(os.environ.get("GUV_DONUS", 20.0))              # trafik gemisi bu kadar dönebilir varsayımı (vapurlar dönerek geçiyor)
KARA_ADIM = 6              # sığ su kontrolü: önümüzdeki 6 adım (3 dk)
KARA_PAY_M = 80.0          # sığ suya bundan yakın geçmek cezalandırılır
ROTA_SAPMA = (0.0, -5.0, 5.0, -10.0, 10.0, -1.0, 1.0)   # -1/1 = fizik sınırı kadar
HIZ_SAPMA = tuple(float(v) for v in os.environ.get("GUV_HIZ", "0").split(","))   # varsayılan: hıza dokunma, yalnızca yana açıl


def gerekli_mesafe(t):
    """Tahmin ufku uzadıkça belirsizlik artar: 0 sn'de GUVENLI_M, 240 sn'de GUVENLI_M + ~100 m."""
    return GUVENLI_M + float(os.environ.get("GUV_ART", 0.3)) * t


def hiz_konumdan(tablo, trafik, T, pencere=120.0):
    """
    Trafik gemisinin hızını, bildirdiği SOG/COG yerine son 'pencere' saniyedeki konum değişiminden hesaplar.
    Gerekçe: bazı gemiler hatalı COG bildiriyor (örn. acik_01 track 4189: kayıtlar 220° ile 300° arasında
    gidip geliyor, konumu ise 220° yönünde ilerliyor). Yalnızca geçmiş kayıtlar kullanılır (ts <= T).
    """
    if len(tablo) == 0:
        return tablo
    t = trafik["ts"].values
    w = trafik.iloc[np.searchsorted(t, T - pencere, side="left"): np.searchsorted(t, T, side="right")]
    w = w[w.track_id.isin(tablo.track_id) & (w.lat.abs() <= 90) & (w.lon.abs() <= 180)]
    tablo = tablo.copy()
    for tid, g in w.groupby("track_id"):
        g = g.drop_duplicates("ts", keep="last")
        if len(g) < 2 or g.ts.iloc[-1] - g.ts.iloc[0] < 20:
            continue
        dts = g.ts.iloc[-1] - g.ts.iloc[0]
        lat0 = np.radians(g.lat.iloc[-1])
        vx = np.radians(g.lon.iloc[-1] - g.lon.iloc[0]) * R_DUNYA * np.cos(lat0) / dts
        vy = np.radians(g.lat.iloc[-1] - g.lat.iloc[0]) * R_DUNYA / dts
        v = np.hypot(vx, vy)
        if v > 25 * KNOT:            # sıçrama -> güvenme
            continue
        i = tablo.index[tablo.track_id == tid]
        tablo.loc[i, "sog"] = v / KNOT
        tablo.loc[i, "cog"] = np.degrees(np.arctan2(vx, vy)) % 360
    return tablo


def yakinlik_cezasi(sog, cog, tablo):
    """Adaylar (A) için çarpışma cezası ve 'güvenli mi' bayrağı."""
    if tablo is None or len(tablo) == 0:
        return np.zeros(len(sog)), np.ones(len(sog), bool)
    t = np.arange(0.0, UFUK_SN + 1e-9, ORNEK_SN)                                   # (T,)
    ox = (sog * KNOT * np.sin(np.radians(cog)))[:, None, None] * t[None, None, :]  # (A,1,T)
    oy = (sog * KNOT * np.cos(np.radians(cog)))[:, None, None] * t[None, None, :]
    tc = np.concatenate([tablo["cog"].values + d for d in (0.0, -DONUS, DONUS)])
    tv = np.tile(tablo["sog"].values, 3) * KNOT
    tx = np.tile(tablo["x"].values, 3)[None, :, None] + (tv * np.sin(np.radians(tc)))[None, :, None] * t
    ty = np.tile(tablo["y"].values, 3)[None, :, None] + (tv * np.cos(np.radians(tc)))[None, :, None] * t
    d = np.hypot(tx - ox, ty - oy)                                                  # (A,3S,T)
    req = gerekli_mesafe(t)[None, None, :]
    agirlik = np.exp(-t / 120.0)[None, None, :]
    ceza = (np.clip((req - d) / req, 0, None) ** 2 * agirlik).sum(axis=(1, 2))
    return ceza, ~(d < req).any(axis=(1, 2))


class Guvenlik:
    def __init__(self, harita):
        self.harita = harita
        self.yasak = shapely.union_all([harita.kara, harita.sig_su])          # puanlamadaki karaya oturma alanı
        shapely.prepare(self.yasak)
        self.yasak_m = shapely.transform(self.yasak, lambda c: np.column_stack(self.xy(c[:, 1], c[:, 0])))
        shapely.prepare(self.yasak_m)
        self.tetik_sayisi = 0

    @staticmethod
    def xy(lat, lon, lat0=41.1, lon0=29.05):
        return (np.radians(np.asarray(lon, float) - lon0) * R_DUNYA * np.cos(np.radians(lat0)),
                np.radians(np.asarray(lat, float) - lat0) * R_DUNYA)

    def kara_cezasi(self, lat, lon, cog, sog, dt):
        """Her aday için önümüzdeki KARA_ADIM adım: (yasak alana değiyor mu, yaklaşma cezası)."""
        n = len(cog)
        la, lo = np.full(n, lat, float), np.full(n, lon, float)
        LA, LO = [la], [lo]
        for _ in range(KARA_ADIM):
            la, lo = ilerlet(la, lo, cog, sog, dt)
            la, lo = np.asarray(la, float), np.asarray(lo, float)
            LA.append(la); LO.append(lo)
        LA, LO = np.stack(LA, 1), np.stack(LO, 1)                                    # (A, K+1)
        cizgi = shapely.linestrings(np.stack([LO, LA], axis=2))
        deg = shapely.intersects(self.yasak, cizgi).astype(float)
        x, y = self.xy(LA[:, 1:], LO[:, 1:])
        mes = shapely.distance(self.yasak_m, shapely.points(x.ravel(), y.ravel())).reshape(n, KARA_ADIM)
        yakin = (np.clip((KARA_PAY_M - mes) / KARA_PAY_M, 0, None) ** 2).sum(axis=1)
        return deg, yakin

    def uygula(self, durum, rota, hiz, trafik, senaryo):
        f, k = senaryo["fizik"], senaryo["cpa_kontrol"]
        rmax = f["rota_degisim_max_derece"]

        def kirp(r, h):
            fark = np.clip((r - durum["cog"] + 180) % 360 - 180, -rmax, rmax)
            h = np.clip(h, max(f["sog_min_kn"], durum["sog"] - f["hiz_degisim_max_kn"]),
                        min(f["sog_max_kn"], durum["sog"] + f["hiz_degisim_max_kn"]))
            return (durum["cog"] + fark) % 360, h

        rota, hiz = kirp(np.array([rota], float), np.array([hiz], float))
        tablo = cpa_tablosu(durum["lat"], durum["lon"], durum["cog"], durum["sog"], durum["ts"], trafik,
                            yas_max=k["kayit_yasi_max_sn"], yaricap_nm=1.5)
        tablo = hiz_konumdan(tablo, trafik, durum["ts"])
        _, guvenli = yakinlik_cezasi(hiz, rota, tablo)
        deg, _ = self.kara_cezasi(durum["lat"], durum["lon"], rota, hiz, senaryo["adim_sn"])
        if guvenli[0] and deg[0] == 0:
            return float(rota[0]), float(hiz[0]), False          # model kararı aynen

        ar, ah = [], []
        for dr in ROTA_SAPMA:
            r = rota[0] + (dr if abs(dr) > 1 else dr * 2 * rmax)
            for dh in HIZ_SAPMA:
                ar.append(r); ah.append(hiz[0] + dh)
        ar, ah = kirp(np.array(ar), np.array(ah))
        c_ceza, _ = yakinlik_cezasi(ah, ar, tablo)
        deg, yakin = self.kara_cezasi(durum["lat"], durum["lon"], ar, ah, senaryo["adim_sn"])
        sapma = (((ar - rota[0] + 180) % 360 - 180) / 10.0) ** 2 + ((ah - hiz[0]) / 0.8) ** 2 * 0.5 \
            + np.clip(hiz[0] - ah, 0, None) * 1.0                                   # yavaşlamaya ek ceza
        maliyet = 50.0 * c_ceza + 1000.0 * deg + 20.0 * yakin + sapma
        i = int(np.argmin(maliyet))
        self.tetik_sayisi += 1
        return float(ar[i]), float(ah[i]), True
