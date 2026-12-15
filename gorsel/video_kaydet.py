"""
Görünümden MP4 video (kriter 16: en az 24 FPS, en fazla 3 dk; hız çarpanı ekranda yazar).

    pip install playwright && python -m playwright install chromium
    python gorsel/video_kaydet.py final_01 --hiz 40 --fps 30 --cikti video/final_01.mp4

Önce: python gorsel/gorsel_veri.py finaller/final_01.json cikti
Sayfanın saatini kare kare ilerletir (gerçek zamanlı kayıt değil), bu yüzden yavaş bilgisayarda da akıcı çıkar.
ffmpeg gerekir (PATH'te olmalı).
"""
import argparse
import asyncio
import subprocess
from pathlib import Path

from playwright.async_api import async_playwright

KOK = Path(__file__).resolve().parent


async def kaydet(a):
    sayfa = (KOK / "gorunum" / "index.html").resolve().as_uri() + f"?senaryo={a.senaryo}&kayit=1&hiz={a.hiz}"
    cikti = Path(a.cikti); cikti.parent.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        tarayici = await p.chromium.launch(**({"executable_path": a.chrome} if a.chrome else {}),
                                           args=["--allow-file-access-from-files"])
        pg = await tarayici.new_page(viewport={"width": a.genislik, "height": a.yukseklik})
        await pg.goto(sayfa)
        await pg.wait_for_function("window.HAZIR===true", timeout=120000)
        sure = await pg.evaluate("window.KAYIT_API.sure")
        kare_sayisi = int(min(sure / a.hiz, a.max_sn) * a.fps) + 1
        print(f"{a.senaryo}: {sure:.0f} sn senaryo, {a.hiz}x hız -> {kare_sayisi / a.fps:.0f} sn video, {kare_sayisi} kare")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps),
                               "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                               "-pix_fmt", "yuv420p", str(cikti)], stdin=subprocess.PIPE)
        for i in range(kare_sayisi):
            await pg.evaluate(f"window.KAYIT_API.kare({i}, {a.fps})")
            ff.stdin.write(await pg.screenshot(type="jpeg", quality=90))
            if i % (a.fps * 10) == 0:
                print(f"  {i}/{kare_sayisi}")
        ff.stdin.close(); ff.wait()
        await tarayici.close()
    print(f"yazıldı: {cikti}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("senaryo")
    ap.add_argument("--hiz", type=float, default=40, help="simülasyon hız çarpanı (ekranda yazar)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max_sn", type=float, default=175, help="video üst sınırı (kural: 3 dk)")
    ap.add_argument("--genislik", type=int, default=1920)
    ap.add_argument("--yukseklik", type=int, default=1080)
    ap.add_argument("--chrome", default=None, help="kurulu Chrome yolu (playwright chromium yoksa)")
    ap.add_argument("--cikti", default="video/video.mp4")
    asyncio.run(kaydet(ap.parse_args()))
