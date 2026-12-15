"""
Güvenlik katmanı ayar araması: SON MODELİNİZLE 10 senaryonun hepsinde çarpışma / karaya oturma /
fizik ihlali / çıkamama olmayan ayarları bulur, aralarından açık senaryo puanı en iyi olanı önerir.

    python guvenlik_ayar_ara.py            (model değişince yeniden çalıştırın; birkaç dakika sürer)

Çıktı: önerilen ayar -> kod/guvenlik_ayar.json (calistir.py bunu otomatik okur)
"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PY = sys.executable
AYARLAR = [  # GUV_M, GUV_ART, GUV_DONUS, GUV_UFUK
    (100, 0.3, 20, 150), (100, 0.2, 10, 180), (80, 0.3, 15, 150), (120, 0.2, 15, 180),
    (90, 0.3, 20, 150), (110, 0.3, 20, 150), (100, 0.4, 20, 150), (100, 0.3, 30, 150),
    (100, 0.3, 20, 120), (100, 0.3, 20, 180), (80, 0.4, 25, 150), (120, 0.3, 25, 120),
]
BASELINE = {"acik_01": (140.2, 177.8, 0.49), "acik_02": (56.3, 277.5, 1.02), "acik_03": (47.8, 296.1, 1.02)}
SENARYOLAR = sorted((KOK / "senaryolar").glob("*.json")) + sorted((KOK / "finaller").glob("*.json"))


def kos(is_):
    i, f = is_
    m, a, d, u = AYARLAR[i]
    env = dict(os.environ, GUV_M=str(m), GUV_ART=str(a), GUV_DONUS=str(d), GUV_UFUK=str(u), GUV_AYAR_DOSYASI="yok")
    cikti = KOK / "_ayar_ara" / f"a{i}"
    subprocess.run([PY, "-X", "utf8", str(KOK / "kod" / "calistir.py"), str(f), str(cikti)], env=env,
                   capture_output=True)
    return i


def degerlendir(i):
    cikti = KOK / "_ayar_ara" / f"a{i}"
    rapor = ""
    for k in ("senaryolar", "finaller"):
        rapor += subprocess.run([PY, "-X", "utf8", str(KOK / "kontrol.py"), k, str(cikti)], capture_output=True,
                                text=True, encoding="utf-8", errors="replace").stdout
    hata = (len(re.findall("UYARI çarpışma", rapor)) + len(re.findall(r"karaya oturma: [1-9]", rapor))
            + len(re.findall("çıkış YOK", rapor)) + len(re.findall("UYARI fizik", rapor)) + len(re.findall("HATA", rapor)))
    puan = 0.0
    for sid, y, z, h in re.findall(r"=== (\w+) ===(?:(?!===).)*?yol ([\d.]+) m, zaman ([\d.]+) sn, hız ([\d.]+) kn",
                                   rapor, re.S):
        b = BASELINE.get(sid)
        if b:
            for v, bv, alt in zip((float(y), float(z), float(h)), b, (25, 30, 0.2)):
                puan += 5 * max(0.0, 1 - v / max(bv, alt))
    mesafe = [int(x) for x in re.findall(r"en yakın geçiş: (\d+) m", rapor)]
    return hata, puan, min(mesafe) if mesafe else 0


if __name__ == "__main__":
    isler = [(i, f) for i in range(len(AYARLAR)) for f in SENARYOLAR]
    print(f"{len(AYARLAR)} ayar x {len(SENARYOLAR)} senaryo = {len(isler)} koşu ...")
    with ThreadPoolExecutor(max_workers=int(os.environ.get("ISCI", max(1, (os.cpu_count() or 2) - 1)))) as ex:
        for n, _ in enumerate(ex.map(kos, isler), 1):
            if n % 20 == 0:
                print(f"  {n}/{len(isler)}")
    sonuc = []
    for i, a in enumerate(AYARLAR):
        h, p, mn = degerlendir(i)
        sonuc.append((h, -p, -mn, i))
        print(f"ayar {i:2d} M={a[0]} ART={a[1]} DONUS={a[2]} UFUK={a[3]}: hata {h}, açık puan {p:5.2f}/45, en yakın {mn} m")
    sonuc.sort()
    h, p, mn, i = sonuc[0]
    m, a, d, u = AYARLAR[i]
    (KOK / "kod" / "guvenlik_ayar.json").write_text(json.dumps(
        {"GUV_M": m, "GUV_ART": a, "GUV_DONUS": d, "GUV_UFUK": u, "hata": h, "acik_puan": -p}, indent=1),
        encoding="utf-8")
    print(f"\nÖNERİLEN: ayar {i} (hata {h}, açık puan {-p:.2f}) -> kod/guvenlik_ayar.json")
    if h > 0:
        print("UYARI: hiçbir ayar sıfır hata vermedi; sonucu bana gönderin.")
