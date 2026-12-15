"""
Eğitim seti üretici: kesilmis_gecisler.csv -> 30 sn adımlı (özellik, hedef) tablosu

Kullanım (paket kök klasöründe):
    python egitim_seti.py --paket . --cikis egitim_seti.parquet

Her satır = bir geçişte bir 30 sn adım.
  Özellikler : o anki durum (s, e, sog, eksene göre rota, önceki adım değişimleri,
               gemi boyutları, ilerideki eksen virajı)
  Hedef      : bir sonraki adımın dcog (derece) ve dsog (knot) değişimi
               -> senaryodaki fizik sınırlarına kırpılmış
Model aynı arayüzle senaryoda çalışır: durum -> (dcog, dsog) -> ilerlet().
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ADIM = 30.0
ROTA_MAX, HIZ_MAX = 14.9, 0.8          # senaryo "fizik" alanı
SOG_MIN, SOG_MAX = 0.5, 13.3
ILERI_M = (500, 1000, 2000, 4000)      # viraj önizleme mesafeleri

# Açık senaryolarla birebir aynı geçişler -> eğitimden çıkar (test için)
ACIK_SENARYO_GECISLERI = {"12781_1789187319", "16192_1788515442", "3832_1792672479"}


def aci_fark(a, b):
    """a - b, [-180, 180) aralığında."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def temizle(d):
    """Ham AIS kurallarına göre geçersiz kayıtları at (README: lat 91, lon 181, sog 102.3, cog 360)."""
    gecerli = (d.lat.between(-90, 90) & d.lon.between(-180, 180)
               & d.sog.notna() & (d.sog < 102.2)
               & d.cog.notna() & (d.cog < 360))
    d = d[gecerli]
    d = d.drop_duplicates("ts", keep="last").sort_values("ts")      # aynı ts -> sonraki geçerli
    d = d[d.sog <= 16.0]                                            # tankerde fiziksel üst sınır
    # konum sıçraması: hem öncekine hem sonrakine göre ima edilen hız > 20 kn olan tekil nokta
    for _ in range(2):
        y = np.radians(d.lat.values); x = np.radians(d.lon.values) * np.cos(y)
        m = np.hypot(np.diff(x), np.diff(y)) * 6371000.0
        v = m / np.maximum(np.diff(d.ts.values), 1) / 0.5144
        once = np.r_[0, v]; sonra = np.r_[v, 0]
        d = d[~((once > 20) & (sonra > 20))]
    return d


def yeniden_ornekle(d):
    """Girişten (relative_ts=0) çıkışa 30 sn ızgara. COG unwrap ile interpole edilir."""
    t = d.relative_ts.to_numpy(float)
    izgara = np.arange(0.0, t[-1] + 1e-9, ADIM)
    izgara = izgara[izgara >= t[0]]
    cog_u = np.degrees(np.unwrap(np.radians(d.cog.to_numpy(float))))
    return pd.DataFrame({
        "t": izgara,
        "lat": np.interp(izgara, t, d.lat),
        "lon": np.interp(izgara, t, d.lon),
        "sog": np.interp(izgara, t, d.sog),
        "cog": np.interp(izgara, t, cog_u) % 360.0,
        # ızgara noktasına en yakın gerçek kaydın uzaklığı: büyükse interpolasyon güvenilmez
        "kayit_uzakligi_sn": np.min(np.abs(izgara[:, None] - t[None, :]), axis=1),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paket", default=".")
    ap.add_argument("--cikis", default="egitim_seti.parquet")
    ap.add_argument("--dogrulama_orani", type=float, default=0.15)
    args = ap.parse_args()
    p = Path(args.paket)

    sys.path.insert(0, str(p / "kod"))
    sys.path.insert(0, str(p))
    from bogaz import Eksen

    katalog = pd.read_csv(p / "veri" / "gecis_katalogu.csv", dtype={"passage_id": str})
    kes = pd.read_csv(p / "veri" / "kesilmis_gecisler.csv", dtype={"passage_id": str})
    eksen = Eksen(p / "veri" / "eksen.csv")

    # --- hangi geçişler ---
    uygun = katalog[katalog.egitime_uygun.astype(bool)].copy()
    uygun = uygun[~uygun.passage_id.isin(ACIK_SENARYO_GECISLERI)]
    print(f"eğitime uygun: {len(uygun)} (veri_hatasi işaretli {uygun.veri_hatasi.sum()} -> çıkarıldı)")
    # veri_hatasi: çok noktalı konum/hız bozulmaları var (örn. 17263_1789840397) -> dışarıda
    uygun = uygun[~uygun.veri_hatasi.astype(bool)]

    # eksik boyutları sınıf medyanıyla doldur (draft %3, nadiren beam/boy)
    for c in ["length_m", "beam_m", "draft_m"]:
        uygun[c + "_eksik"] = uygun[c].isna()
        uygun[c] = uygun[c].fillna(uygun.groupby("sinif")[c].transform("median"))
    uygun.loc[uygun.beam_m < 5, "beam_m"] = np.nan          # örn. boy 170, en 2 -> hatalı
    uygun["beam_m"] = uygun.beam_m.fillna(uygun.length_m * 0.16)
    meta = uygun.set_index("passage_id")

    # --- geçiş başına 30 sn ızgara ---
    parcalar, atlanan = [], 0
    gecis = kes[kes.phase.isin(["gecis", "kenar", "on_gozlem"])]
    for pid, d in gecis.groupby("passage_id"):
        if pid not in meta.index:
            continue
        d = temizle(d)
        if len(d) < 30:
            atlanan += 1
            continue
        r = yeniden_ornekle(d)
        r["passage_id"] = pid
        parcalar.append(r)
    df = pd.concat(parcalar, ignore_index=True)
    print(f"{df.passage_id.nunique()} geçiş, {len(df)} adım (atlanan {atlanan})")

    # --- eksen koordinatları (README: parçalar halinde ver) ---
    S, E, H = [], [], []
    for i in range(0, len(df), 3000):
        s, e, h = eksen.s_e(df.lat.values[i:i + 3000], df.lon.values[i:i + 3000])
        S.append(s); E.append(e); H.append(h)
    df["s"], df["e"], df["eksen_yon"] = np.concatenate(S), np.concatenate(E), np.concatenate(H)
    df["cog_eksen"] = aci_fark(df.cog, df.eksen_yon)       # + : eksenin sağına dönük

    # ilerideki viraj: s+Δ noktasındaki eksen yönü - şimdiki
    s_tab = eksen.s0 + eksen.L / 2
    for m in ILERI_M:
        idx = np.clip(np.searchsorted(s_tab, df.s + m), 0, len(eksen.yon) - 1)
        df[f"viraj_{m}"] = aci_fark(eksen.yon[idx], df.eksen_yon)
    df["kalan_m"] = eksen.uzunluk - df.s

    # --- geçmiş ve hedef (geçiş içinde kaydırma) ---
    g = df.groupby("passage_id", sort=False)
    df["dcog_onceki"] = aci_fark(df.cog, g.cog.shift(1))
    df["dsog_onceki"] = df.sog - g.sog.shift(1)
    df["dcog_onceki2"] = g.dcog_onceki.shift(1)
    df["e_onceki"] = df.e - g.e.shift(1)                     # yanal kayma hızı (m/adım)
    df["dcog_hedef"] = np.clip(aci_fark(g.cog.shift(-1), df.cog), -ROTA_MAX, ROTA_MAX)
    df["dsog_hedef"] = np.clip(g.sog.shift(-1) - df.sog, -HIZ_MAX, HIZ_MAX)

    # gemi bilgisi
    for c in ["length_m", "beam_m", "draft_m", "sinif", "track_id", "veri_hatasi"]:
        df[c] = df.passage_id.map(meta[c])

    # eğitim satırı = girişten sonra, hedefi ve geçmişi tanımlı, kayda yakın ızgara noktası
    df["kullan"] = (df.t >= 0) & df.dcog_hedef.notna() & df.dcog_onceki2.notna() \
                   & (df.kayit_uzakligi_sn <= 60)

    # doğrulama ayrımı: GEMİ bazında (aynı tanker birden çok geçiş yapıyor -> sızıntı olmasın)
    rng = np.random.default_rng(42)
    gemiler = df.track_id.unique()
    dog = set(rng.choice(gemiler, int(len(gemiler) * args.dogrulama_orani), replace=False))
    df["bolum"] = np.where(df.track_id.isin(dog), "dogrulama", "egitim")

    df.to_parquet(args.cikis, index=False)
    k = df[df.kullan]
    print(f"kaydedildi: {args.cikis}  | kullanılabilir satır {len(k)} "
          f"(eğitim {int((k.bolum == 'egitim').sum())}, doğrulama {int((k.bolum == 'dogrulama').sum())})")


if __name__ == "__main__":
    main()
