# freebird-autonomous-tanker-captain
Autonomous AI-based vessel navigation and collision avoidance system for safe tanker passage through the Istanbul Strait – EGETHON 2026 (3rd Place).
<div align="center">

# 🚢 Freebird · Boğaz'ın Yapay Kaptanı

**İstanbul Boğazı'nı güneyden kuzeye geçen bir tankeri, gerçek kaptan gibi ve çarpışmadan geçiren yapay kaptan**

*Boğaz Tanker Hackathonu · 12 Aralık 2026*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Ensemble-9ACD32)
![scikit--learn](https://img.shields.io/badge/scikit--learn-MLP-F7931E?logo=scikitlearn&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-3D%20Köprüüstü-000000?logo=threedotjs)
![Offline](https://img.shields.io/badge/çalışma-internetsiz-success)

![Köprüüstü görünümü](docs/kopruustu.jpg)

</div>

---

## 📌 Özet

| | Sonuç |
|---|---|
| 🛡️ **Güvenlik** | 7 final senaryosunun **7'sinde** çarpışma, karaya oturma ve fizik ihlali **yok**; örnek kaptan (baseline) 7 finalin 4'ünde çarpışıyor |
| 🧠 **Model** | Ensemble (0,6 LightGBM + 0,4 MLP), 5 algoritma × 2 veri kaynağı içinden seçildi |
| 📈 **Benzerlik** | Hiç görülmemiş gemilerde kriter 1–3 puanı: **doğrulama 4,70 / test 4,40** (15 üzerinden, baseline = 0) |
| ⏱️ **Varış zamanı** | Açık senaryolarda hata 1,5 ile 9 kat azaldı (acik_02: 277 sn → 31 sn) |
| 🔁 **Tekrarlanabilirlik** | Deterministik: aynı senaryo iki kez çalıştırıldığında izler bayt bayt aynı |

Problemi bir **makine öğrenmesi projesi** olarak ele aldık: veri → preprocess → model karşılaştırma → güvenlik katmanı → görselleştirme.

---

## 🗺️ Nasıl çalışıyor?

```
senaryo.json
    │
    ▼
kod/calistir.py ── her 30 sn ──►  Model (Ensemble)  ──►  Güvenlik katmanı  ──►  ilerlet()
    │                              Δrota, Δhız tahmini     tehlike varsa yana açıl
    │                              (kaptan.py)             (guvenlik.py)
    ▼
cikti/iz_*.csv + cpa_*.csv  ──►  kontrol.py (puanlayıcıyla aynı kontrol)
    │
    └──►  gorsel/gorsel_veri.py  ──►  gorsel/gorunum/index.html  (3D köprüüstü + 2D harita)
```

---

## 🧹 Preprocess: veri sızıntısına çok dikkat ettik

53 günlük ham AIS verisi (15 milyon kayıt) doğrudan kullanılmadı. Her adımda aynı kuralı izledik: **ölç → karar ver → not et.**

1. **Temizlik:** ITU geçersiz kodları (sog 102,3, lat 91…), tekrarlanan kayıtlar, imkânsız hızlar
2. **Kinematik tutarlılık:** konumdan hesaplanan hız ile SOG arasındaki uyumsuzluk %5,6'dan %1,9'a indi
3. **Geçiş segmentasyonu:** 41,02° / 41,22° K kapıları arası; çıkardığımız geçişler organizatör kataloğuyla 53 geçişte birebir eşleşti
4. **Kalite filtresi ve 30 sn'ye yeniden örnekleme:** senaryo adımıyla aynı; rota dairesel interpolasyonla
5. **Anomali etiketleme:** hatalar silinmeden önce etiketlendi (genel veride 3,26 milyon kayıt, 11 anomali türü)
6. **Gemi bazında bölme:** aynı tanker hem eğitimde hem testte **asla** yer almıyor; açık senaryolar eğitimden çıkarıldı
7. **Aynı özellik kodu:** özellikler eğitimde ve simülasyonda aynı fonksiyonla hesaplanıyor (`kaptan.py`, `cpa.py`)

> 💡 **Bulgu:** 200 m'den büyük tankerler zamanlarının **%58'inde** ayırım hattının solunda, derin suyu izleyerek geçiyor. Model bunu gerçek kaptanlardan öğrendi.

![Anomaliler](grafikler/08_anomali_turleri.png)

---

## 🧠 Model karşılaştırması

Modelleri tek adım hatasıyla değil, **jürinin puanlama formülüyle kapalı döngüde** ölçtük: her model gerçek bir başlangıç noktasından bırakılıyor ve çıkışa kadar kendi kararlarıyla gidiyor. (Tek adımda iyi görünen kNN, kapalı döngüde 5 geçişte karaya oturdu.)

![Model karşılaştırması](grafikler/01_model_karsilastirma.png)

**Ana bulgular**
1. **Kazanan Ensemble:** doğrulama 4,70, test 4,40. İki puanın birbirine yakın olması modelin ezberlemediğini gösteriyor.
2. **Az ama temiz veri işe yarıyor:** yalnızca 28 temiz geçişle eğitilen LightGBM (Huber kaybı) 4,69 alıyor.
3. **Ek özellikler fark yaratıyor:** geçmiş 300 sn hızı ve 200 m+ referans eğrileri LightGBM'in puanını 3,38'den 4,17'ye çıkarıyor (≈ %23).
4. **Seçim yalnızca doğrulama puanıyla yapıldı;** test kümesi seçimde hiç kullanılmadı.

| Model | Hiperparametreler |
|---|---|
| LightGBM | 31 yaprak, öğrenme hızı 0,05, 400 ağaç, min 40 örnek/yaprak, alt örnekleme 0,8 / 0,9 |
| MLP | 64-64 nöron, L2 1e-3, erken durdurma, standartlaştırma |
| Ensemble | 0,6 LightGBM + 0,4 MLP: ağaçların basamaklı kararlarını MLP yumuşatıyor |

---

## 🛡️ Güvenlik katmanı

Trafik gerçek AIS kayıtlarından oynatılıyor ve diğer gemiler yol vermiyor. Her adımda modelin kararıyla önümüzdeki 2 dakikaya bakılıyor:
- **Tehlike yoksa** modelin kararı **aynen** uygulanıyor (adımların çoğu böyle).
- **Tehlike varsa** yalnızca **yana açılma** yapılıyor; hıza dokunulmuyor (hız müdahalesi zaman hatasını 70 sn'den 440 sn'ye çıkarıyordu).
- Trafiğin hızı bildirilen COG'dan değil, son 2 dakikadaki konum değişiminden hesaplanıyor (bazı gemiler hatalı rota bildiriyor).
- Karaya oturma, puanlayıcının yasak alanıyla (kara ve 10 m'den sığ su) 3 dakika ileriye bakılarak kontrol ediliyor.

![Finallerde en yakın geçiş](grafikler/05_finaller_en_yakin_gecis.png)

**Bilinçli bir denge:** model tek başına gerçek ize daha yakın gidiyor ama çarpışabiliyor. Çarpışan bir finalde rota, zaman ve hız puanlarının üçü de sıfırlandığı için güvenliği seçtik.

| | acik_01 rota hatası | acik_03 rota hatası |
|---|---|---|
| Model tek başına | 95 m | 49 m |
| Model + güvenlik katmanı | 107 m | 118 m |

Dört kaçınma yaklaşımını denedik ve ölçtük:

| Yaklaşım | Kurala göre hatalı final | Gövdesi örtüşen final |
|---|---|---|
| Baseline (kaçınma yok) | 4/7 | 5/7 |
| **Nokta mesafeli + ayar araması (seçilen)** | **0/7** | 3/7 (tek adım, ≤ 3 m) |
| Gövde (boy × en) mesafeli | 1–5/7 | 2–6/7 |
| Dinamik korumalı alan + yumuşak dümen | 1–3/7 | 2–4/7 |

---

## 📊 Baseline ile karşılaştırma

![Açık senaryolarda hata](grafikler/02_acik_hatalar_baseline_vs_model.png)

![Hız ve yan konum profili](grafikler/04_profil_acik_02.png)

---

## 🎯 CPA/TCPA ve risk skoru

- **CPA/TCPA** kurallardaki 8.4 tanımının birebir uygulaması (`kod/cpa.py`); kurallardaki örnek satırlar aynen üretiliyor (örn. 0,308 nm / 194,3 sn).
- **Risk skoru (0–100):** her gemi için yaklaşma mesafesi, yaklaşmanın zamanı ve gemi boyu; bunlara sığ suya yakınlık ekleniyor. 70 ve üstü **ALARM**, 40 ve üstü **UYARI**.

![CPA ve risk](grafikler/06_cpa_risk_zaman_final_07.png)

---

## 🎥 3D köprüüstü ve 2D harita

Internetsiz çalışan Three.js görünümü:
- Kaptanın gözünden pruva, kıyılar ve köprüler
- AR etiketlerinde CPA, TCPA ve **gövdeye mesafe**
- Gemiler tipine ve gerçek boyuna göre çiziliyor (tanker, kargo, vapur, römorkör, gezi teknesi)
- Kuş bakışı pencere, 2D harita, canlı CPA tablosu ve zaman grafiği
- Konumu sıçrayan gemiler **⚠ AIS sıçraması** olarak işaretleniyor

![Köprü altından geçiş](docs/kopru_alti.jpg)

<details>
<summary>🌌 Bonus: gotik "Yıldızlı Gece" teması (<code>index_gotik.html</code>)</summary>

![Gotik tema](docs/gotik.jpg)

</details>

---

## ⚙️ Kurulum ve çalıştırma

```bash
pip install -r kod/requirements.txt
```

```bash
# 1) Eğitim tablosu ve model karşılaştırması (en iyi model kod/modeller/ altına kaydedilir)
python egitim_seti.py --paket . --cikis egitim_seti.parquet
python kod/model_egit.py

# 2) Güvenlik ayarı araması (isteğe bağlı; sonuç kod/guvenlik_ayar.json)
python guvenlik_ayar_ara.py

# 3) Tüm senaryoları çalıştır ve kontrol et
python calistir_hepsi.py
python kontrol.py finaller cikti

# 4) Görselleştirme
python gorsel/gorsel_veri.py finaller/final_01.json cikti
# Chrome'da aç: gorsel/gorunum/index.html?senaryo=final_01

# 5) Sunum grafikleri
python grafikler.py
```

## 📁 Klasör yapısı

```
kod/
  calistir.py        simülasyon döngüsü (karar = model + güvenlik)
  kaptan.py          ortak özellik kodu (eğitim = simülasyon)
  model_egit.py      5 algoritma × 2 veri kaynağı karşılaştırması
  guvenlik.py        yanal kaçınma ve karaya oturma kontrolü
  cpa.py · risk.py   CPA/TCPA (kurallar 8.4) ve risk skoru
gorsel/              3D/2D görünüm ve video kaydı
grafikler.py         sunum grafikleri
egitim_seti.py       eğitim tablosu
guvenlik_ayar_ara.py güvenlik parametre araması
calistir_hepsi.py    tüm senaryolar + özet
```

> ⚠️ Yarışma veri paketi (AIS, harita, senaryolar) organizatörlere aittir ve bu repoda yer almaz. Kodu çalıştırmak için paketi kök klasöre koyun.

---

## 🔍 Dürüst sınırlar ve sonraki adımlar

- Güvenlik katmanı rota benzerliğinden bir miktar ödün veriyor (bilinçli bir seçim).
- Puanlama nokta mesafesini ölçüyor; gövde boyutunu hesaba katan kaçınma denendi ama yoğun küçük tekne trafiğinde daha kötü sonuç verdi.
- Konumu aniden sıçrayan küçük teknelerde kaçınmanın sınırı var.
- **Sonraki adımlar:** trafiği gören ve kaçınmayı da gerçek kaptanlardan öğrenen bir model; hazırlanan veri genişletme setinin (52.860 satır) modele bağlanması; omurga altı boşluk (draft–derinlik) kontrolü.

---

<div align="center">

**Freebird** · Yaşar Üniversitesi Bilgisayar Mühendisliği

</div>
