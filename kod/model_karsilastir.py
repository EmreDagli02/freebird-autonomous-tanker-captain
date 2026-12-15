"""
Model karşılaştırması (kriter 9 ve 19): Baseline, Ridge, kNN, LightGBM, MLP

    python kod/model_karsilastir.py --tablo egitim_seti.parquet

1) Tek adım hatası : doğrulama satırlarında Δcog ve Δsog MAE
2) Kapalı döngü    : her doğrulama geçişinde model gerçek başlangıçtan bırakılır, çıkışa kadar
                     kendi kararlarıyla gider; kontrol.py'deki ölçümle yol / zaman / hız hatası
                     ve puanlamadaki formülle (baseline'a göre) 0-5 puan hesaplanır.
Seçim kapalı döngü puanına göre yapılır; seçilen model kod/modeller/secilen_model.joblib'e yazılır.
Bölme gemi bazındadır (egitim_seti.py), açık senaryo geçişleri eğitimde yoktur.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
sys.path[:0] = [str(KOD), str(KOK)]
from bogaz import ilerlet                                                   # noqa: E402
from kaptan import OZELLIKLER, aci_fark, eksen_yukle, ozellikler, s_e_parcali  # noqa: E402

TOHUM = 42
FIZIK = {"rota": 14.9, "hiz": 0.8, "sog_min": 0.5, "sog_max": 13.3}
CIKIS_ENLEM, MAX_ADIM = 41.22, 400
BASLA_ADIM = 2            # t=60 sn: iki adımlık geçmiş gerçekten alınır


# ------------------------------------------------------------------ modeller
def modeller(izgara=False):
    from lightgbm import LGBMRegressor
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def lgbm(yaprak=31, lr=0.05, agac=400):
        return MultiOutputRegressor(LGBMRegressor(num_leaves=yaprak, learning_rate=lr, n_estimators=agac,
                                                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                                                  colsample_bytree=0.9, random_state=TOHUM, deterministic=True,
                                                  force_row_wise=True, n_jobs=1, verbose=-1))

    def mlp(katman=(64, 64), alfa=1e-3):
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=katman, alpha=alfa,
                                                                   early_stopping=True, max_iter=200,
                                                                   random_state=TOHUM)),
            transformer=StandardScaler())

    m = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "kNN (k=30)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=30, weights="distance")),
        "LightGBM": lgbm(),
        "MLP (64-64)": mlp(),
    }
    if izgara:   # hiperparametre analizi
        m.update({
            "LightGBM yaprak=15": lgbm(yaprak=15), "LightGBM yaprak=63": lgbm(yaprak=63),
            "LightGBM lr=0.1 agac=200": lgbm(lr=0.1, agac=200),
            "MLP (32)": mlp((32,)), "MLP (128-64)": mlp((128, 64)), "MLP alfa=1e-2": mlp(alfa=1e-2),
            "kNN (k=10)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")),
            "kNN (k=80)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=80, weights="distance")),
        })
    return m


class Baseline:
    """Örnek kaptan: hız -> 9,1 kn, rota eksen yönünden arctan(e/300) kadar eksene doğru."""
    def __init__(self, eksen):
        self.eksen = eksen


# ------------------------------------------------------------------ veri
def tablo_hazirla(yol, eksen):
    df = pd.read_parquet(yol).sort_values(["passage_id", "t"]).reset_index(drop=True)
    _, e, _ = s_e_parcali(eksen, df.lat.values, df.lon.values)
    df["_e"] = e
    g = df.groupby("passage_id", sort=False)
    X, _ = ozellikler(eksen, df.lat.values, df.lon.values, df.cog.values, df.sog.values,
                      g.cog.shift(1).values, g.sog.shift(1).values, g.cog.shift(2).values,
                      g["_e"].shift(1).values, df.length_m.values, df.beam_m.values, df.draft_m.values)
    X.index = df.index
    tamam = df.kullan.values & X.notna().all(axis=1).values & df.dcog_hedef.notna().values
    return df, X, tamam


# ------------------------------------------------------------------ kapalı döngü
def kapali_dongu(model, eksen, baslangic, gemi):
    """baslangic: geçiş başına (lat, lon, cog, sog, cog_1, sog_1, cog_2, e_1) dizileri. Toplu simülasyon."""
    lat, lon, cog, sog, cog_1, sog_1, cog_2, e_1 = [np.array(v, float) for v in baslangic]
    n = len(lat)
    iz = [[(0.0, lat[i], lon[i], cog[i], sog[i])] for i in range(n)]
    aktif = np.ones(n, bool)
    for k in range(1, MAX_ADIM + 1):
        if not aktif.any():
            break
        a = np.flatnonzero(aktif)
        if isinstance(model, Baseline):
            _, e, h = s_e_parcali(eksen, lat[a], lon[a])
            hedef_rota = (h - np.degrees(np.arctan(e / 300.0))) % 360
            dcog, dsog = aci_fark(hedef_rota, cog[a]), 9.1 - sog[a]
        else:
            X, e = ozellikler(eksen, lat[a], lon[a], cog[a], sog[a], cog_1[a], sog_1[a], cog_2[a], e_1[a],
                              gemi["length_m"][a], gemi["beam_m"][a], gemi["draft_m"][a])
            y = np.asarray(model.predict(X.values)).reshape(len(a), 2)
            dcog, dsog = y[:, 0], y[:, 1]
        dcog = np.clip(dcog, -FIZIK["rota"], FIZIK["rota"])
        yeni_sog = np.clip(sog[a] + np.clip(dsog, -FIZIK["hiz"], FIZIK["hiz"]), FIZIK["sog_min"], FIZIK["sog_max"])
        yeni_cog = (cog[a] + dcog) % 360
        yl, yo = ilerlet(lat[a], lon[a], yeni_cog, yeni_sog, 30.0)
        cog_2[a], cog_1[a], sog_1[a], e_1[a] = cog_1[a], cog[a], sog[a], e
        lat[a], lon[a], cog[a], sog[a] = np.asarray(yl), np.asarray(yo), yeni_cog, yeni_sog
        for j, i in enumerate(a):
            iz[i].append((30.0 * k, lat[i], lon[i], cog[i], sog[i]))
        aktif[a[lat[a] >= CIKIS_ENLEM]] = False
    return [pd.DataFrame(z, columns=["ts", "lat", "lon", "cog", "sog"]) for z in iz]


def puan(hata, base, alt):
    return 5.0 * max(0.0, 1.0 - hata / max(base, alt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tablo", default=str(KOK / "egitim_seti.parquet"))
    ap.add_argument("--kesilmis", default=str(KOK / "veri" / "kesilmis_gecisler.csv"))
    ap.add_argument("--izgara", action="store_true", help="hiperparametre analizi için ek modeller")
    ap.add_argument("--cikti", default=str(KOK / "sonuclar"))
    args = ap.parse_args()
    np.random.seed(TOHUM)
    import kontrol   # puanlamadaki ölçüm (iz_metrikleri) ve karaya oturma kontrolü

    eksen = eksen_yukle()
    t0 = time.time()
    df, X, tamam = tablo_hazirla(args.tablo, eksen)
    egit = tamam & (df.bolum.values == "egitim")
    dog = tamam & (df.bolum.values == "dogrulama")
    Y = df[["dcog_hedef", "dsog_hedef"]].values
    print(f"eğitim {egit.sum()} satır, doğrulama {dog.sum()} satır ({time.time() - t0:.0f} sn)")

    # kapalı döngü başlangıçları: doğrulama geçişlerinin t=60 satırı
    gecis = df[df.bolum == "dogrulama"].groupby("passage_id")
    bas = []
    for pid, d in gecis:
        d = d.reset_index(drop=True)
        if len(d) <= BASLA_ADIM + 10:
            continue
        k = BASLA_ADIM
        bas.append((pid, d.lat[k], d.lon[k], d.cog[k], d.sog[k], d.cog[k - 1], d.sog[k - 1], d.cog[k - 2],
                    np.nan, d.length_m[k], d.beam_m[k],
                    d.draft_m[k], d.t[k], d.sinif[k]))
    bas = pd.DataFrame(bas, columns=["pid", "lat", "lon", "cog", "sog", "cog_1", "sog_1", "cog_2", "e_1",
                                     "length_m", "beam_m", "draft_m", "t_bas", "sinif"])
    # e_1: önceki adımın gerçek konumunun e değeri
    onceki = df[df.bolum == "dogrulama"].groupby("passage_id").nth(BASLA_ADIM - 1).set_index("passage_id")
    bas["e_1"] = onceki.loc[bas.pid, "_e"].values
    kes = pd.read_csv(args.kesilmis, dtype={"passage_id": str})
    kes = kes[kes.phase == "gecis"]
    gercek = {pid: d.assign(ts=d.relative_ts)[["ts", "lat", "lon", "sog"]] for pid, d in kes.groupby("passage_id")}
    baslangic = [bas[c].values for c in ["lat", "lon", "cog", "sog", "cog_1", "sog_1", "cog_2", "e_1"]]
    gemi = {c: bas[c].values for c in ["length_m", "beam_m", "draft_m"]}
    print(f"kapalı döngü: {len(bas)} doğrulama geçişi")

    adaylar = {"Baseline (örnek kaptan)": Baseline(eksen), **modeller(args.izgara)}
    sonuc, gecis_sonuc, egitilmis = [], [], {}
    for ad, m in adaylar.items():
        t1 = time.time()
        if not isinstance(m, Baseline):
            m.fit(X.values[egit], Y[egit])
            egitilmis[ad] = m
            p = np.asarray(m.predict(X.values[dog])).reshape(-1, 2)
            mae_c, mae_s = np.mean(np.abs(p[:, 0] - Y[dog, 0])), np.mean(np.abs(p[:, 1] - Y[dog, 1]))
        else:
            mae_c = mae_s = np.nan
        t_egit = time.time() - t1
        izler = kapali_dongu(m, eksen, baslangic, gemi)
        for i, z in enumerate(izler):
            pid = bas.pid[i]
            z = z.assign(ts=z.ts + bas.t_bas[i])
            met = kontrol.iz_metrikleri(z, gercek[pid])
            gecis_sonuc.append({"model": ad, "passage_id": pid, "sinif": bas.sinif[i], **met,
                                "cikti": bool(z.lat.iloc[-1] >= CIKIS_ENLEM),
                                "karaya_oturma": kontrol.HARITA.karaya_oturma_adimi(z.lat.values, z.lon.values)})
        print(f"  {ad:28s} eğitim+sim {time.time() - t1:5.0f} sn")
        sonuc.append({"model": ad, "mae_dcog": mae_c, "mae_dsog": mae_s, "egitim_sn": round(t_egit, 1)})

    g = pd.DataFrame(gecis_sonuc)
    base = g[g.model.str.startswith("Baseline")].set_index("passage_id")
    for kol, alt, ad in [("yol_hatasi_m", 25, "puan_yol"), ("zaman_hatasi_sn", 30, "puan_zaman"),
                         ("hiz_hatasi_kn", 0.2, "puan_hiz")]:
        g[ad] = [puan(h, base.loc[p, kol], alt) for h, p in zip(g[kol], g.passage_id)]
    g.loc[(g.karaya_oturma > 0) | (~g.cikti), ["puan_yol", "puan_zaman", "puan_hiz"]] = 0.0
    g["puan_1_3"] = g[["puan_yol", "puan_zaman", "puan_hiz"]].sum(axis=1)

    def ozet(alt):
        return alt.groupby("model", sort=False).agg(
            yol_m=("yol_hatasi_m", "mean"), zaman_sn=("zaman_hatasi_sn", "mean"), hiz_kn=("hiz_hatasi_kn", "mean"),
            karaya_oturan=("karaya_oturma", lambda v: int((v > 0).sum())), puan_1_3=("puan_1_3", "mean"))

    tablo = pd.DataFrame(sonuc).set_index("model").join(ozet(g)).join(
        ozet(g[g.sinif.isin(["200–250", "250+"])])[["yol_m", "zaman_sn", "hiz_kn", "puan_1_3"]], rsuffix="_200m+")
    cikti = Path(args.cikti); cikti.mkdir(exist_ok=True)
    tablo.round(3).to_csv(cikti / "model_karsilastirma.csv")
    g.to_csv(cikti / "model_gecis_detay.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n", tablo.round(2).to_string())

    # seçim: 200 m+ gemilerdeki kapalı döngü puanı (finallerin hepsi 250 m+), eşitlikte genel puan
    ml = tablo.drop(index=[i for i in tablo.index if i.startswith("Baseline")])
    secilen = ml.sort_values(["puan_1_3_200m+", "puan_1_3"], ascending=False).index[0]
    (KOD / "modeller").mkdir(exist_ok=True)
    son = egitilmis[secilen]
    son.fit(X.values[egit | dog], Y[egit | dog])          # seçilen model tüm eğitim+doğrulama ile yeniden
    joblib.dump({"ad": secilen, "model": son, "ozellikler": OZELLIKLER}, KOD / "modeller" / "secilen_model.joblib")
    (cikti / "secim.json").write_text(json.dumps({"secilen": secilen, "olcut": "200 m+ kapalı döngü puanı (1-3)"},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSEÇİLEN: {secilen}  -> kod/modeller/secilen_model.joblib")


if __name__ == "__main__":
    main()
