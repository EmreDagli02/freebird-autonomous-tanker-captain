"""
Sunum grafikleri (PNG, 1600x900 civarı) -> grafikler/

    python grafikler.py

Önce: python kod/model_egit.py  (sonuclar/model_karsilastirma_v2.csv ve kod/modeller/secilen_model.joblib)
Script baseline'ı (ornek/calistir.py) ve modelimizi (kod/calistir.py) açık senaryolarda ve finallerde çalıştırır
(~3 dk), sonra şu grafikleri yazar:
  01 model karşılaştırması (kriter 9, 19)          05 finallerde güvenlik: en yakın geçiş (kriter 1-3, 6)
  02 açık senaryolarda hata: baseline vs model      06 CPA ve risk skoru zaman içinde (kriter 6, 14, 17)
  03 açık senaryolarda izler (harita)              07 özellik önemi (kriter 9)
  04 eksen boyunca yan konum ve hız profili        08 genel AIS verisinde anomaliler (kriter 20)
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import shape  # noqa: E402

KOK = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path[:0] = [str(KOK / "kod"), str(KOK)]
import kontrol  # noqa: E402

PY = sys.executable
CIKTI = KOK / "grafikler"; CIKTI.mkdir(exist_ok=True)
GECICI = KOK / "_grafik_kosu"
# renkler: rol başına sabit (doğrulanmış kategorik palet sırası)
MAVI, TURUNCU, AQUA, SARI = "#257de0", "#f47230", "#00b894", "#f2a600"
GERCEK, METIN, IKINCIL, IZGARA, KRITIK = "#191919", "#191919", "#666666", "#e6e6e6", "#dc3c3d"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": METIN, "xtick.color": IKINCIL,
                     "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 110, "savefig.bbox": "tight", "legend.frameon": False})
ACIK = sorted((KOK / "senaryolar").glob("acik_*.json"))
FINAL = sorted((KOK / "finaller").glob("*.json"))


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=130); plt.close(fig); print("  ->", CIKTI / ad)


def kos():
    for etiket, betik in [("baseline", KOK / "ornek" / "calistir.py"), ("model", KOK / "kod" / "calistir.py")]:
        for f in ACIK + FINAL:
            hedef = GECICI / etiket
            if not (hedef / f"iz_{f.stem}.csv").exists():
                subprocess.run([PY, "-X", "utf8", str(betik), str(f), str(hedef)], capture_output=True)
        print(f"  {etiket}: {len(list((GECICI / etiket).glob('iz_*.csv')))} iz")


def iz_oku(etiket, sid, s):
    iz = pd.read_csv(GECICI / etiket / f"iz_{sid}.csv")
    return kontrol.cikisa_kes(iz, s)[0]


def senaryo(f):
    return json.loads(Path(f).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ 01
def g01_model():
    t = pd.read_csv(KOK / "sonuclar" / "model_karsilastirma_v2.csv")
    t["etiket"] = [m if k == "-" else f"{m}\n[{k.split(':')[0]}: {'takım verisi' if k.startswith('A') else 'tüm geçişler'}]"
                   for k, m in zip(t.kaynak, t.model)]
    t = t.sort_values("puan_dogrulama")
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(t)); h = 0.38
    ax.barh(y + h / 2, t.puan_dogrulama, h - 0.04, color=MAVI, label="doğrulama (8 geçiş)")
    ax.barh(y - h / 2, t.puan_test, h - 0.04, color=TURUNCU, label="test (8 geçiş)")
    for i, (v, w) in enumerate(zip(t.puan_dogrulama, t.puan_test)):
        ax.text(v + 0.05, i + h / 2, f"{v:.2f}", va="center", fontsize=10, color=METIN)
        ax.text(w + 0.05, i - h / 2, f"{w:.2f}", va="center", fontsize=10, color=IKINCIL)
    ax.set_yticks(y, t.etiket, fontsize=10); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kriter 1-3 tahmini puanı (15 üzerinden, kurallar 11.1 formülü, kapalı döngü)")
    ax.set_title("Model karşılaştırması: finallere benzeyen 180 m+ geçişlerde kapalı döngü puanı", loc="left", fontsize=14)
    ax.legend(loc="lower right")
    kaydet(fig, "01_model_karsilastirma.png")


# ------------------------------------------------------------------ 02, 03, 04
def g02_04_acik():
    satir, izler = [], {}
    for f in ACIK:
        s = senaryo(f); sid = s["senaryo_id"]; gercek = pd.DataFrame(s["gercek_iz"])
        izler[sid] = (s, gercek, iz_oku("baseline", sid, s), iz_oku("model", sid, s))
        for etiket in ("baseline", "model"):
            m = kontrol.iz_metrikleri(izler[sid][2 if etiket == "baseline" else 3], gercek)
            satir.append({"senaryo": sid, "kaptan": etiket, **m})
    d = pd.DataFrame(satir)
    d.to_csv(CIKTI / "02_acik_hatalar.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (kol, birim, ad) in zip(axs, [("yol_hatasi_m", "m", "Rota (yan konum) hatası"),
                                          ("zaman_hatasi_sn", "sn", "Varış zamanı hatası"),
                                          ("hiz_hatasi_kn", "kn", "Hız hatası")]):
        p = d.pivot(index="senaryo", columns="kaptan", values=kol)
        x = np.arange(len(p)); w = 0.36
        ax.bar(x - w / 2, p["baseline"], w - 0.04, color=TURUNCU, label="Baseline (örnek kaptan)")
        ax.bar(x + w / 2, p["model"], w - 0.04, color=MAVI, label="Yapay kaptanımız")
        for i in range(len(p)):
            ax.text(i - w / 2, p["baseline"].iloc[i], f"{p['baseline'].iloc[i]:.0f}" if birim != "kn" else f"{p['baseline'].iloc[i]:.2f}",
                    ha="center", va="bottom", fontsize=9, color=IKINCIL)
            ax.text(i + w / 2, p["model"].iloc[i], f"{p['model'].iloc[i]:.0f}" if birim != "kn" else f"{p['model'].iloc[i]:.2f}",
                    ha="center", va="bottom", fontsize=9, color=METIN)
        ax.set_xticks(x, p.index); ax.set_title(f"{ad} ({birim})", loc="left"); ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    fig.suptitle("Açık senaryolarda gerçek tankere göre ortalama hata (düşük = daha iyi)", x=0.01, ha="left", fontsize=14)
    kaydet(fig, "02_acik_hatalar_baseline_vs_model.png")

    # 03 harita
    h = json.loads((KOK / "veri" / "statik_harita.geojson").read_text(encoding="utf-8"))
    kara = [shape(f["geometry"]) for f in h["features"] if f["properties"].get("nesne") == "LNDARE"
            and f["geometry"]["type"] in ("Polygon", "MultiPolygon")]
    sig = [shape(f["geometry"]) for f in h["features"] if f["properties"].get("nesne") == "DEPARE"
           and f["geometry"]["type"] in ("Polygon", "MultiPolygon") and f["properties"].get("DRVAL2") is not None
           and float(f["properties"]["DRVAL2"]) <= 10]

    def zemin(ax):
        for grup, renk in [(sig, "#cfe3f2"), (kara, "#e9e2d0")]:
            for g in grup:
                for p in getattr(g, "geoms", [g]):
                    ax.fill(*p.exterior.xy, color=renk, lw=0)
        ax.set_xlim(28.985, 29.145); ax.set_ylim(41.015, 41.225); ax.set_aspect(1 / np.cos(np.radians(41.12)))
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([])

    fig, axs = plt.subplots(1, 3, figsize=(15, 8))
    for ax, (sid, (s, gercek, base, model)) in zip(axs, izler.items()):
        zemin(ax)
        ax.plot(gercek.lon, gercek.lat, color=GERCEK, lw=1.6, ls="--", label="Gerçek tanker")
        ax.plot(base.lon, base.lat, color=TURUNCU, lw=2, label="Baseline")
        ax.plot(model.lon, model.lat, color=MAVI, lw=2, label="Yapay kaptanımız")
        ax.set_title(f"{sid} · {s['gemi']['length_m']:.0f} m", loc="left")
    axs[0].legend(loc="lower right")
    fig.suptitle("Açık senaryolarda izler (açık mavi: 10 m'den sığ su, puanlamada yasak alan)", x=0.01, ha="left", fontsize=14)
    kaydet(fig, "03_acik_izler_harita.png")

    # 04 profiller (her açık senaryo için)
    for sid, (s, gercek, base, model) in izler.items():
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        for df, renk, ad, ls in [(gercek, GERCEK, "Gerçek tanker", "--"), (base, TURUNCU, "Baseline", "-"),
                                 (model, MAVI, "Yapay kaptanımız", "-")]:
            df = df[(df.lat.abs() <= 90) & (df.lon.abs() <= 180)]
            S, E, _ = kontrol.EKSEN.s_e(df.lat.values, df.lon.values)
            sog = pd.to_numeric(df.sog, errors="coerce").values
            ok = sog < 102
            a1.plot(S / 1000, E, color=renk, lw=1.8, ls=ls, label=ad)
            a2.plot(S[ok] / 1000, sog[ok], color=renk, lw=1.8, ls=ls, label=ad)
        a1.axhline(0, color="#999999", lw=0.8)
        a1.set_ylabel("eksene yan uzaklık e (m)\n+ = sancak"); a2.set_ylabel("hız SOG (kn)")
        a2.set_xlabel("eksen boyunca ilerleme s (km)")
        a1.legend(loc="upper right", ncol=3)
        a1.set_title(f"{sid}: eksen boyunca yan konum ve hız (kriter 1, 3, 4)", loc="left", fontsize=14)
        kaydet(fig, f"04_profil_{sid}.png")


# ------------------------------------------------------------------ 05, 06
def g05_06_final():
    satir, risk_veri = [], {}
    import risk
    from cpa import cpa_tablosu, trafik_hazirla
    for f in FINAL:
        s = senaryo(f); sid = s["senaryo_id"]
        tr = kontrol.trafik_hazirla(s)
        for etiket in ("baseline", "model"):
            iz = iz_oku(etiket, sid, s)
            y = kontrol.en_yakin_gemi(s, iz, tr)
            kara = kontrol.HARITA.karaya_oturma_adimi(iz.lat.values, iz.lon.values)
            satir.append({"final": sid, "kaptan": etiket, "en_yakin_m": y.mesafe_m.min(),
                          "carpisma_adim": int((y.mesafe_m < 50).sum()), "karaya_oturma_adim": kara})
    d = pd.DataFrame(satir); d.to_csv(CIKTI / "05_finaller_guvenlik.csv", index=False)
    p = d.pivot(index="final", columns="kaptan", values="en_yakin_m")
    c = d.pivot(index="final", columns="kaptan", values="carpisma_adim")
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(p)); w = 0.36
    ax.bar(x - w / 2, p["baseline"], w - 0.04, color=TURUNCU, label="Baseline (örnek kaptan)")
    ax.bar(x + w / 2, p["model"], w - 0.04, color=MAVI, label="Yapay kaptanımız (model + güvenlik katmanı)")
    ax.axhline(50, color=KRITIK, lw=1.5, ls="--"); ax.text(-0.55, 52, "çarpışma sınırı 50 m", color=KRITIK, ha="left", fontsize=10)
    for i, sid in enumerate(p.index):
        for dx, et in [(-w / 2, "baseline"), (w / 2, "model")]:
            v = p.loc[sid, et]
            ax.text(i + dx, v + 3, f"{v:.0f}", ha="center", fontsize=9, color=METIN)
            if c.loc[sid, et] > 0:
                ax.text(i + dx, v + 12, "✕", ha="center", fontsize=13, color=KRITIK, fontweight="bold")
    ax.set_xticks(x, p.index); ax.grid(axis="x", visible=False); ax.set_ylabel("en yakın geçiş (m)  ·  ✕ = çarpışma")
    nb, nm = int((c["baseline"] > 0).sum()), int((c["model"] > 0).sum())
    ax.set_title(f"Finallerde en yakın geçiş: baseline {nb}/7 finalde çarpışıyor, yapay kaptanımız {nm}/7",
                 loc="left", fontsize=14)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    kaydet(fig, "05_finaller_en_yakin_gecis.png")

    # 06: en dar finalde CPA ve risk zaman içinde
    sid = d[d.kaptan == "model"].sort_values("en_yakin_m").final.iloc[0]
    f = KOK / "finaller" / f"{sid}.json"; s = senaryo(f); iz = iz_oku("model", sid, s)
    tr = trafik_hazirla(s["trafik"])
    zaman, mincpa, skor, yakin = [], [], [], []
    for r in iz.itertuples():
        t = tr[tr.ts <= r.ts]
        c_ = cpa_tablosu(r.lat, r.lon, r.cog, r.sog, r.ts, t)
        gr = risk.gemi_riskleri(c_.cpa_nm, c_.tcpa_sn, c_.mesafe_m, c_.length_m)
        sk, _, _ = risk.toplam_risk(gr, 500.0)
        zaman.append((r.ts - s["t0_ts"]) / 60); skor.append(sk)
        yak = c_[c_.tcpa_sn >= 0]
        mincpa.append(yak.cpa_nm.min() if len(yak) else np.nan); yakin.append(c_.mesafe_m.min() if len(c_) else np.nan)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    a1.plot(zaman, mincpa, color=MAVI, lw=1.8, label="yaklaşan gemiler arasında en küçük CPA (nm)")
    a1.plot(zaman, np.array(yakin) / 1852, color=AQUA, lw=1.8, label="en yakın geminin şu anki mesafesi (nm)")
    a1.set_ylim(0, 1.0); a1.set_ylabel("nm"); a1.legend(loc="upper left", bbox_to_anchor=(0, 1.0), facecolor="white", framealpha=0.9, frameon=True)
    a2.fill_between(zaman, skor, color="#f47230", alpha=0.25, lw=0); a2.plot(zaman, skor, color=TURUNCU, lw=1.8)
    a2.axhline(70, color=KRITIK, ls="--", lw=1); a2.text(zaman[-1], 72, "ALARM 70", color=KRITIK, ha="right")
    a2.axhline(40, color="#d28e05", ls="--", lw=1); a2.text(zaman[-1], 42, "UYARI 40", color="#d28e05", ha="right")
    a2.set_ylim(0, 100); a2.set_ylabel("risk skoru (0-100)"); a2.set_xlabel("dakika")
    a1.set_title(f"{sid}: CPA ve risk skorunun zaman içindeki değişimi (kriter 6, 17)", loc="left", fontsize=14)
    kaydet(fig, f"06_cpa_risk_zaman_{sid}.png")


# ------------------------------------------------------------------ 07
def g07_onem():
    import joblib
    p = joblib.load(KOK / "kod" / "modeller" / "secilen_model.joblib")
    m = p["model"]
    lgbm = m.modeller[0] if hasattr(m, "modeller") else m
    if not hasattr(lgbm, "estimators_"):
        print("  (özellik önemi: seçilen modelde LightGBM yok, atlandı)"); return
    onem = np.mean([e.booster_.feature_importance("gain") / e.booster_.feature_importance("gain").sum()
                    for e in lgbm.estimators_], axis=0)
    t = pd.Series(onem, index=p["ozellikler"]).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(t.index, t.values * 100, color=MAVI, height=0.7)
    for i, v in enumerate(t.values * 100):
        ax.text(v + 0.3, i, f"%{v:.1f}", va="center", fontsize=9, color=METIN)
    ax.set_xlabel("katkı payı (LightGBM kazanç, Δcog ve Δsog ortalaması, %)"); ax.grid(axis="y", visible=False)
    ax.set_title("Seçilen modelde en önemli 15 özellik (kriter 9)", loc="left", fontsize=14)
    kaydet(fig, "07_ozellik_onemi.png")


# ------------------------------------------------------------------ 08
def g08_anomali():
    yol = KOK / "prep_out" / "anomalies" / "genel" / "ozet_gunluk.csv"
    if not yol.exists():
        print("  (anomali özeti yok, atlandı)"); return
    d = pd.read_csv(yol)
    tip = {}
    for k in d.columns:
        if ":" in k:
            ad = k.split(":", 1)[1]; tip[ad] = tip.get(ad, 0) + d[k].fillna(0).sum()
    for k in ["duplicates", "lat91", "lon181", "sog102.3", "cog360", "hdg511", "rot-128"]:
        if k in d:
            tip[f"geçersiz/tekrar: {k}"] = d[k].fillna(0).sum()
    adlar = {"time_shift": "zaman kayması", "pos_outlier": "konum aykırı", "sog_vs_track": "SOG ≠ izden hız",
             "heading_vs_cog": "pruva ≠ rota", "heading_rate": "imkânsız pruva değişimi", "pos_jump": "konum sıçraması",
             "stale_position": "donmuş konum", "cog_vs_track": "COG ≠ iz yönü", "sog_accel": "imkânsız ivme",
             "sog_spike": "hız sıçraması", "rot_vs_heading": "ROT ≠ pruva değişimi"}
    t = pd.Series({adlar.get(k, k): v for k, v in tip.items() if v > 0}).sort_values()
    toplam = int(d.records.sum())
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(t.index, t.values, color=MAVI, height=0.7)
    for i, v in enumerate(t.values):
        ax.text(v, i, f" {int(v):,}  (%{v / toplam * 100:.2f})".replace(",", "."), va="center", fontsize=9, color=METIN)
    ax.set_xlabel("kayıt sayısı"); ax.grid(axis="y", visible=False)
    ax.set_title(f"Genel AIS verisinde anomaliler: {len(d)} gün, {toplam:,} kayıt (kriter 20)".replace(",", "."),
                 loc="left", fontsize=14)
    kaydet(fig, "08_anomali_turleri.png")


if __name__ == "__main__":
    print("1/2 kaptanlar çalıştırılıyor (baseline + model, açık + final) ...")
    kos()
    print("2/2 grafikler ...")
    for g in (g01_model, g02_04_acik, g05_06_final, g07_onem, g08_anomali):
        try:
            g()
        except Exception as ex:                      # bir grafik hata verirse diğerleri yine çıksın
            print(f"  HATA {g.__name__}: {ex}")
    print(f"bitti -> {CIKTI}")
