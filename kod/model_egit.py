"""
Model eğitimi ve karşılaştırma (kriter 7, 9, 19) - takımın preprocess çıktısıyla.

    python kod/model_egit.py --prep prep_out --tablo egitim_seti.parquet

Değerlendirme kümesi HER ZAMAN takımın val/test geçişleridir (finallere benzeyen 180 m+ gemiler, gemi bazında ayrılmış).
Karşılaştırılanlar:
  veri kaynağı : (A) takımın train_30s'i (28 geçiş, 180 m+)  (B) organizatör geçişlerinin tümü (val/test gemileri çıkarılmış)
  özellikler   : temel / temel + geçmiş hız + 200 m+ referans eğrileri
  modeller     : Ridge, MLP, LightGBM (L2), LightGBM (Huber), Ensemble (0.6 LightGBM + 0.4 MLP)
Ölçüm: kapalı döngü (model gerçek başlangıçtan bırakılır, çıkışa kadar kendi kararlarıyla gider) ve kontrol.py'deki
yol / zaman / hız hatası; puan = kurallar 11.1 formülü (baseline'a göre). Seçim doğrulama (val) puanına göre,
test puanı ayrıca raporlanır.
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
from bogaz import ilerlet                                                          # noqa: E402
from kaptan import (EK, TEMEL, Ortalama, aci_fark, eksen_yukle, ozellikler,           # noqa: E402
                    referans_egri, s_e_parcali)

TOHUM = 42
FIZIK = {"rota": 14.9, "hiz": 0.8, "sog_min": 0.5, "sog_max": 13.3}
CIKIS_ENLEM, MAX_ADIM, BASLA = 41.22, 400, 2
KOLON = ["passage_id", "track_id", "t", "lat", "lon", "cog", "sog", "length_m", "beam_m", "draft_m", "sinif",
         "kullan", "dcog_hedef", "dsog_hedef", "bolum"]


# ------------------------------------------------------------------ veri
def takim_oku(prep):
    p = Path(prep)
    parca = []
    for ad, bolum in [("train_30s.csv", "egitim"), ("val_30s.csv", "dogrulama"), ("test_30s.csv", "test")]:
        d = pd.read_csv(p / ad)
        d = d.rename(columns={"target_dcog_deg": "dcog_hedef", "target_dsog_kn": "dsog_hedef"})
        d["t"] = d["adim"] * 30.0
        d["kullan"] = d.get("interp_long_gap", 0).fillna(0).astype(int) == 0
        d["bolum"] = bolum
        parca.append(d[KOLON])
    return pd.concat(parca, ignore_index=True)


def tum_oku(tablo, takim):
    d = pd.read_parquet(tablo)
    d["track_id"] = d["track_id"].astype(int)
    disari = set(takim.loc[takim.bolum != "egitim", "track_id"].astype(int))       # val/test gemileri -> sızıntı yok
    d = d[~d.track_id.isin(disari)].copy()
    d["bolum"] = "egitim"
    return d[KOLON]


def gecmis_hizlari(kesilmis):
    k = pd.read_csv(kesilmis, dtype={"passage_id": str})
    o = k[(k.phase == "on_gozlem") & (k.sog < 30)]
    return o.groupby("passage_id").sog.mean().to_dict(), k[k.phase == "gecis"]


def ozellik_tablosu(df, eksen, sog_gecmis, ref):
    df = df.sort_values(["passage_id", "t"]).reset_index(drop=True)
    _, e, _ = s_e_parcali(eksen, df.lat.values, df.lon.values)
    df["_e"] = e
    g = df.groupby("passage_id", sort=False)
    ilk = g.sog.transform("first")
    sg = df.passage_id.map(sog_gecmis).fillna(ilk).values
    X, _ = ozellikler(eksen, df.lat.values, df.lon.values, df.cog.values, df.sog.values,
                      g.cog.shift(1).values, g.sog.shift(1).values, g.cog.shift(2).values, g["_e"].shift(1).values,
                      df.length_m.values, df.beam_m.values, df.draft_m.values, sg, ref)
    X.index = df.index
    tamam = df.kullan.values & X[TEMEL].notna().all(axis=1).values & df.dcog_hedef.notna().values \
        & df.dsog_hedef.notna().values
    return df, X, tamam, sg


# ------------------------------------------------------------------ modeller
def lgbm(amac="regression"):
    from lightgbm import LGBMRegressor
    from sklearn.multioutput import MultiOutputRegressor
    return MultiOutputRegressor(LGBMRegressor(objective=amac, num_leaves=31, learning_rate=0.05, n_estimators=400,
                                              min_child_samples=40, subsample=0.8, subsample_freq=1,
                                              colsample_bytree=0.9, random_state=TOHUM, deterministic=True,
                                              force_row_wise=True, n_jobs=1, verbose=-1))


def mlp():
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return TransformedTargetRegressor(regressor=make_pipeline(
        StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, early_stopping=True, max_iter=300,
                                       random_state=TOHUM)), transformer=StandardScaler())


def ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


# ------------------------------------------------------------------ kapalı döngü
class Baseline:
    pass


def kapali_dongu(model, ozl, eksen, bas, ref):
    lat, lon, cog, sog, cog_1, sog_1, cog_2, e_1 = [bas[c].values.astype(float).copy() for c in
                                                    ["lat", "lon", "cog", "sog", "cog_1", "sog_1", "cog_2", "e_1"]]
    n = len(lat)
    iz = [[(0.0, lat[i], lon[i], cog[i], sog[i])] for i in range(n)]
    aktif = np.ones(n, bool)
    for k in range(1, MAX_ADIM + 1):
        if not aktif.any():
            break
        a = np.flatnonzero(aktif)
        if isinstance(model, Baseline):
            _, e, h = s_e_parcali(eksen, lat[a], lon[a])
            dcog, dsog = aci_fark((h - np.degrees(np.arctan(e / 300.0))) % 360, cog[a]), 9.1 - sog[a]
        else:
            X, e = ozellikler(eksen, lat[a], lon[a], cog[a], sog[a], cog_1[a], sog_1[a], cog_2[a], e_1[a],
                              bas.length_m.values[a], bas.beam_m.values[a], bas.draft_m.values[a],
                              bas.sog_gecmis.values[a], ref)
            y = np.asarray(model.predict(X[ozl].values)).reshape(len(a), 2)
            dcog, dsog = y[:, 0], y[:, 1]
        dcog = np.clip(dcog, -FIZIK["rota"], FIZIK["rota"])
        yeni_sog = np.clip(sog[a] + np.clip(dsog, -FIZIK["hiz"], FIZIK["hiz"]), FIZIK["sog_min"], FIZIK["sog_max"])
        yeni_cog = (cog[a] + dcog) % 360
        yl, yo = ilerlet(lat[a], lon[a], yeni_cog, yeni_sog, 30.0)
        cog_2[a], cog_1[a], sog_1[a], e_1[a] = cog_1[a], cog[a], sog[a], e
        lat[a], lon[a], cog[a], sog[a] = np.asarray(yl), np.asarray(yo), yeni_cog, yeni_sog
        for i in a:
            iz[i].append((30.0 * k, lat[i], lon[i], cog[i], sog[i]))
        aktif[a[lat[a] >= CIKIS_ENLEM]] = False
    return [pd.DataFrame(z, columns=["ts", "lat", "lon", "cog", "sog"]) for z in iz]


def baslangiclar(df, sg_map, kes_gecis):
    rows = []
    for pid, d in df[df.bolum.isin(["dogrulama", "test"])].groupby("passage_id"):
        d = d.sort_values("t").reset_index(drop=True)
        if len(d) <= BASLA + 10 or pid not in kes_gecis:
            continue
        k = BASLA
        rows.append({"pid": pid, "bolum": d.bolum[0], "sinif": d.sinif[0], "lat": d.lat[k], "lon": d.lon[k],
                     "cog": d.cog[k], "sog": d.sog[k], "cog_1": d.cog[k - 1], "sog_1": d.sog[k - 1],
                     "cog_2": d.cog[k - 2], "e_1": d._e[k - 1], "length_m": d.length_m[k], "beam_m": d.beam_m[k],
                     "draft_m": d.draft_m[k], "t_bas": d.t[k], "sog_gecmis": sg_map.get(pid, d.sog[0])})
    return pd.DataFrame(rows)


def puan(h, b, alt):
    return 5.0 * max(0.0, 1.0 - h / max(b, alt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default=str(KOK / "prep_out"))
    ap.add_argument("--tablo", default=str(KOK / "egitim_seti.parquet"))
    ap.add_argument("--kesilmis", default=str(KOK / "veri" / "kesilmis_gecisler.csv"))
    ap.add_argument("--cikti", default=str(KOK / "sonuclar"))
    args = ap.parse_args()
    np.random.seed(TOHUM)
    import kontrol

    eksen = eksen_yukle()
    takim = takim_oku(args.prep)
    sg_map, kes = gecmis_hizlari(args.kesilmis)
    gercek = {pid: d.assign(ts=d.relative_ts)[["ts", "lat", "lon", "sog"]] for pid, d in kes.groupby("passage_id")}
    kaynaklar = {"A: takım train (28 geçiş)": takim}
    if Path(args.tablo).exists():
        kaynaklar["B: tüm geçişler (val/test gemileri hariç)"] = pd.concat(
            [tum_oku(args.tablo, takim), takim[takim.bolum != "egitim"]], ignore_index=True)

    sonuc, detay, egitilmis = [], [], {}
    for kaynak, veri in kaynaklar.items():
        # referans eğri ve draft aralığı: yalnızca o kaynağın EĞİTİM satırlarından, 200 m+ gemiler
        egit_satir = veri[(veri.bolum == "egitim") & (veri.length_m >= 200)]
        s_, e_, _ = s_e_parcali(eksen, egit_satir.lat.values, egit_satir.lon.values)
        ref = referans_egri(s_, e_, egit_satir.sog.values)
        draft_aralik = (float(veri[veri.bolum == "egitim"].draft_m.min()), float(veri[veri.bolum == "egitim"].draft_m.max()))
        veri = veri.assign(draft_m=veri.draft_m.clip(*draft_aralik))
        df, X, tamam, _ = ozellik_tablosu(veri, eksen, sg_map, ref)
        egit = tamam & (df.bolum.values == "egitim")
        Y = df[["dcog_hedef", "dsog_hedef"]].values
        bas = baslangiclar(df, sg_map, gercek)
        print(f"\n[{kaynak}] eğitim {egit.sum()} satır / {df[df.bolum == 'egitim'].passage_id.nunique()} geçiş; "
              f"değerlendirme {len(bas)} geçiş (val {int((bas.bolum == 'dogrulama').sum())}, test {int((bas.bolum == 'test').sum())})")
        adaylar = {"LightGBM (temel özellikler)": (lgbm, TEMEL), "Ridge": (ridge, TEMEL + EK),
                   "MLP": (mlp, TEMEL + EK), "LightGBM": (lgbm, TEMEL + EK),
                   "LightGBM Huber": (lambda: lgbm("huber"), TEMEL + EK)}
        modeller = {}
        if kaynak.startswith("A"):
            modeller["Baseline (örnek kaptan)"] = (Baseline(), TEMEL)
        for ad, (yap, ozl) in adaylar.items():
            m = yap(); m.fit(X[ozl].values[egit], Y[egit]); modeller[ad] = (m, ozl)
        modeller["Ensemble (0.6 LightGBM + 0.4 MLP)"] = (
            Ortalama([modeller["LightGBM"][0], modeller["MLP"][0]], [0.6, 0.4]), TEMEL + EK)
        for ad, (m, ozl) in modeller.items():
            t1 = time.time()
            izler = kapali_dongu(m, ozl, eksen, bas, ref)
            for i, z in enumerate(izler):
                pid = bas.pid[i]
                met = kontrol.iz_metrikleri(z.assign(ts=z.ts + bas.t_bas[i]), gercek[pid])
                detay.append({"kaynak": kaynak if ad[0] != "B" else "-", "model": ad, "passage_id": pid,
                              "bolum": bas.bolum[i], **met, "cikti": bool(z.lat.iloc[-1] >= CIKIS_ENLEM),
                              "karaya": kontrol.HARITA.karaya_oturma_adimi(z.lat.values, z.lon.values)})
            egitilmis[(kaynak, ad)] = {"model": m, "ozellikler": ozl, "ref": ref, "draft_aralik": draft_aralik,
                                       "ad": f"{ad} [{kaynak}]"}
            print(f"  {ad:36s} {time.time() - t1:4.0f} sn")

    g = pd.DataFrame(detay)
    base = g[g.model.str.startswith("Baseline")].set_index("passage_id")
    for kol, alt, ad in [("yol_hatasi_m", 25, "p_yol"), ("zaman_hatasi_sn", 30, "p_zaman"), ("hiz_hatasi_kn", 0.2, "p_hiz")]:
        g[ad] = [puan(h, base.loc[p, kol], alt) for h, p in zip(g[kol], g.passage_id)]
    g.loc[(g.karaya > 0) | ~g.cikti, ["p_yol", "p_zaman", "p_hiz"]] = 0.0
    g["puan"] = g[["p_yol", "p_zaman", "p_hiz"]].sum(axis=1)
    g.loc[g.model.str.startswith("Baseline"), "kaynak"] = "-"
    tablo = g.pivot_table(index=["kaynak", "model"], columns="bolum",
                          values=["yol_hatasi_m", "zaman_hatasi_sn", "hiz_hatasi_kn", "puan"], aggfunc="mean")
    tablo.columns = [f"{a}_{b}" for a, b in tablo.columns]
    tablo["karaya_oturan"] = g.groupby(["kaynak", "model"]).karaya.apply(lambda v: int((v > 0).sum()))
    tablo = tablo.sort_values("puan_dogrulama", ascending=False)
    cikti = Path(args.cikti); cikti.mkdir(exist_ok=True)
    tablo.round(3).to_csv(cikti / "model_karsilastirma_v2.csv")
    g.to_csv(cikti / "model_detay_v2.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
    kol = ["puan_dogrulama", "puan_test", "yol_hatasi_m_dogrulama", "zaman_hatasi_sn_dogrulama",
           "hiz_hatasi_kn_dogrulama", "yol_hatasi_m_test", "zaman_hatasi_sn_test", "hiz_hatasi_kn_test", "karaya_oturan"]
    print("\n", tablo[kol].round(2).to_string())

    aday = tablo[(tablo.index.get_level_values("model") != "Baseline (örnek kaptan)") & (tablo.karaya_oturan == 0)]
    sec = aday.index[0]
    paket = egitilmis[sec]
    (KOD / "modeller").mkdir(exist_ok=True)
    joblib.dump(paket, KOD / "modeller" / "secilen_model.joblib")
    (cikti / "secim_v2.json").write_text(json.dumps({"secilen": paket["ad"], "olcut": "doğrulama kapalı döngü puanı, karaya oturma yok"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSEÇİLEN: {paket['ad']} -> kod/modeller/secilen_model.joblib")


if __name__ == "__main__":
    main()
