"""
Örnek kaptan (baseline) ve teslim iskeleti.

    python calistir.py <senaryo.json> <cikti_klasoru>

cikti_klasoru içine iz_<senaryo_id>.csv ve cpa_<senaryo_id>.csv yazar.

Bu dosyayı paketteki kod/ klasörüne koyun (bogaz.py'nin yanına). eksen.csv'yi şu sırayla arar:
bu dosyanın klasörü, ../veri/, ./veri/.

Bu haliyle baseline'ı çalıştırır: 9,1 kn'ye doğru hızlanır/yavaşlar, rotayı eksen yönünden
arctan(e / 300 m) kadar eksene doğru çevirir, trafiğe bakmaz. Puanlamada baseline kadar hata
yapan iz 0 puan alır; bu dosya bir başlangıç noktasıdır, çözüm değildir.

Sizin değiştireceğiniz yerler:
  karar()          -> kendi modeliniz
  cpa_satirlari()  -> CPA/TCPA hesabınız (bu haliyle boş döner, CPA dosyası yalnızca başlık içerir)
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path[:0] = [str(KOK), str(KOK.parent / "kod")]
from bogaz import Eksen, ilerlet  # noqa: E402
from cpa import cpa_tablosu, trafik_hazirla  # noqa: E402


def eksen_bul():
    for yol in (KOK / "eksen.csv", KOK.parent / "veri" / "eksen.csv", KOK / "veri" / "eksen.csv"):
        if yol.exists():
            return Eksen(yol)
    raise FileNotFoundError("eksen.csv bulunamadı")


EKSEN = eksen_bul()


# ------------------------------------------------------------------ değiştireceğiniz kısım
import numpy as np  # noqa: E402
from kaptan import Model, gecmis_hizi, ozellikler  # noqa: E402

from guvenlik import Guvenlik  # noqa: E402
from harita_kontrol import HaritaKontrol  # noqa: E402

MODEL = Model()          # kod/modeller/secilen_model.joblib (model_karsilastir.py ile seçildi)
GUVENLIK = Guvenlik(HaritaKontrol(KOK if (KOK / "statik_harita.geojson").exists() else KOK.parent / "veri"))
GUVENLIK_ACIK = True     # karşılaştırma için kapatılabilir
_GECMIS = {}             # senaryo_id -> geçmiş kayıtları (gecmis alanı + baslangic)


def _onceki_durum(T, iz, senaryo):
    """T anındaki cog, sog ve e için: kendi izimiz + senaryonun gecmis alanı (yalnızca geçmiş, ileriye bakmaz)."""
    sid = senaryo["senaryo_id"]
    if sid not in _GECMIS:
        g = pd.DataFrame(senaryo["gecmis"])
        g = g[(g.lat.abs() <= 90) & (g.lon.abs() <= 180) & g.sog.notna() & (g.sog < 102.2)
              & g.cog.notna() & (g.cog < 360)]
        _GECMIS[sid] = g[["ts", "lat", "lon", "cog", "sog"]].drop_duplicates("ts", keep="last")
    h = pd.concat([_GECMIS[sid], pd.DataFrame(iz)[["ts", "lat", "lon", "cog", "sog"]]])
    h = h.drop_duplicates("ts", keep="last").sort_values("ts")
    ts = h.ts.values.astype(float)
    cog = np.degrees(np.unwrap(np.radians(h.cog.values.astype(float))))
    f = lambda v: float(np.interp(T, ts, v))                                       # noqa: E731
    return f(cog) % 360, f(h.sog.values), f(h.lat.values), f(h.lon.values)


def karar(durum, iz, trafik, senaryo):
    """
    Bir sonraki adımın rotası (derece) ve hızı (kn): eğitilmiş model Δcog ve Δsog tahmin eder.
    durum : şu anki adım (t, ts, lat, lon, cog, sog)
    iz    : şimdiye kadarki adımlar (liste)
    trafik: yalnızca ts <= durum["ts"] olan trafik kayıtları (DataFrame)
    Dönen değerler sinirla() ile fizik sınırlarına kırpılır.
    """
    T, dt, G = durum["ts"], senaryo["adim_sn"], senaryo["gemi"]
    cog_1, sog_1, lat_1, lon_1 = _onceki_durum(T - dt, iz, senaryo)
    cog_2, _, _, _ = _onceki_durum(T - 2 * dt, iz, senaryo)
    _, e_1, _ = EKSEN.s_e(lat_1, lon_1)
    sog_gecmis = gecmis_hizi(senaryo["gecmis"])
    if not np.isfinite(sog_gecmis):
        sog_gecmis = senaryo["baslangic"]["sog"]
    draft = min(max(G["draft_m"], MODEL.draft_aralik[0]), MODEL.draft_aralik[1])   # eğitim aralığına kırp (final_07: 17 m)
    X, _ = ozellikler(EKSEN, durum["lat"], durum["lon"], durum["cog"], durum["sog"],
                      cog_1, sog_1, cog_2, float(e_1[0]), G["length_m"], G["beam_m"], draft, sog_gecmis, MODEL.ref)
    dcog, dsog = MODEL.tahmin(X)
    rota, hiz = (durum["cog"] + float(dcog[0])) % 360, durum["sog"] + float(dsog[0])
    if GUVENLIK_ACIK:
        rota, hiz, _ = GUVENLIK.uygula(durum, rota, hiz, trafik, senaryo)
    return rota, hiz


def karar_baseline(durum, iz, trafik, senaryo):
    """Organizatörlerin örnek kaptanı (karşılaştırma için saklandı)."""
    _, e, yon = EKSEN.s_e(durum["lat"], durum["lon"])
    rota = (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360
    return rota, 9.1


def cpa_satirlari(durum, trafik, senaryo):
    """
    Bu adım için [(ts, track_id, cpa_nm, tcpa_sn), ...].
    Tanım: kurallar belgesi 8.4 (kod/cpa.py).
    """
    k = senaryo["cpa_kontrol"]
    c = cpa_tablosu(durum["lat"], durum["lon"], durum["cog"], durum["sog"], durum["ts"], trafik,
                    yas_max=k["kayit_yasi_max_sn"], yaricap_nm=k["yaricap_nm"])
    return [(int(durum["ts"]), int(r.track_id), round(float(r.cpa_nm), 4), round(float(r.tcpa_sn), 2))
            for r in c.itertuples(index=False)]


# ------------------------------------------------------------------ iskelet
def sinirla(durum, rota, hiz, f):
    fark = (rota - durum["cog"] + 180) % 360 - 180
    fark = max(-f["rota_degisim_max_derece"], min(f["rota_degisim_max_derece"], fark))
    alt = max(f["sog_min_kn"], durum["sog"] - f["hiz_degisim_max_kn"])
    ust = min(f["sog_max_kn"], durum["sog"] + f["hiz_degisim_max_kn"])
    return (durum["cog"] + fark) % 360, max(alt, min(ust, hiz))


def calistir(senaryo_yolu, cikti):
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    sid, dt, f, b = s["senaryo_id"], s["adim_sn"], s["fizik"], s["baslangic"]
    son_ts = s["t0_ts"] + s["bitis"]["max_sure_sn"]
    tum_trafik = trafik_hazirla(s["trafik"])   # ts sıralı, aynı ts'de dosya sırası korunur

    durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
    iz, cpa = [durum], []
    while True:
        trafik = tum_trafik[tum_trafik["ts"] <= durum["ts"]]          # ileriye bakmak yasak
        cpa += cpa_satirlari(durum, trafik, s)
        if durum["lat"] >= s["bitis"]["cikis_enlemi"] or durum["ts"] + dt > son_ts:
            break
        rota, hiz = sinirla(durum, *karar(durum, iz, trafik, s), f)
        rota, hiz = round(float(rota), 6), round(float(hiz), 6)
        lat, lon = ilerlet(durum["lat"], durum["lon"], rota, hiz, dt)
        durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon),
                 "cog": rota, "sog": hiz}
        iz.append(durum)

    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(iz)[["t", "ts", "lat", "lon", "cog", "sog"]].to_csv(
        cikti / f"iz_{sid}.csv", index=False, float_format="%.8f")
    pd.DataFrame(cpa, columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]).to_csv(cikti / f"cpa_{sid}.csv", index=False)
    print(f"{sid}: {len(iz)} adım, çıkış {'var' if durum['lat'] >= s['bitis']['cikis_enlemi'] else 'yok'}")


if __name__ == "__main__":
    for akim in (sys.stdout, sys.stderr):
        try:
            akim.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if len(sys.argv) != 3:
        sys.exit("kullanım: python calistir.py <senaryo.json> <cikti_klasoru>")
    calistir(sys.argv[1], sys.argv[2])
