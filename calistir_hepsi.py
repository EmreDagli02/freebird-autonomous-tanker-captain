"""
Tüm açık ve final senaryolarını çalıştırır, kontrol.py ile denetler, kısa özet verir.

    python calistir_hepsi.py              -> cikti/ (teslim klasörü)
    python calistir_hepsi.py deneme       -> deneme/ klasörüne
"""
import re
import subprocess
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
cikti = sys.argv[1] if len(sys.argv) > 1 else "cikti"
py = sys.executable

t0 = time.time()
for klasor in ("senaryolar", "finaller"):
    for f in sorted((KOK / klasor).glob("*.json")):
        t = time.time()
        r = subprocess.run([py, "-X", "utf8", str(KOK / "kod" / "calistir.py"), str(f), cikti], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        print(f"{f.stem:10s} {time.time() - t:5.1f} sn  {(r.stdout or r.stderr).strip().splitlines()[-1]}")

rapor = ""
for klasor in ("senaryolar", "finaller"):
    r = subprocess.run([py, "-X", "utf8", str(KOK / "kontrol.py"), klasor, cikti], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    rapor += r.stdout
print("\n--- ÖZET ---")
print("çarpışan senaryo :", len(re.findall("UYARI çarpışma", rapor)))
print("karaya oturan    :", len(re.findall(r"karaya oturma: [1-9]", rapor)))
print("çıkışa varmayan  :", len(re.findall("çıkış YOK", rapor)))
print("fizik ihlali     :", len(re.findall("UYARI fizik", rapor)))
for sid, y, z, h in re.findall(r"=== (\w+) ===(?:(?!===).)*?yol ([\d.]+) m, zaman ([\d.]+) sn, hız ([\d.]+) kn", rapor, re.S):
    print(f"{sid}: yol {y} m, zaman {z} sn, hız {h} kn")
for sid, m in re.findall(r"=== (\w+) ===(?:(?!===).)*?en yakın geçiş: (\d+) m", rapor, re.S):
    print(f"{sid}: en yakın geçiş {m} m")
print(f"toplam {time.time() - t0:.0f} sn")
# NOT: teslimde kullanılacak kontrol_raporu.txt için en son: python kontrol.py finaller cikti
