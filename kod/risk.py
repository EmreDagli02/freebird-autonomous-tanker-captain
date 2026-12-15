"""
Risk skoru (0-100): tankerin ve çevresinin hareketini birlikte kullanır (kriter 6).

  çarpışma riski (her gemi i için):
      yakınlık  = exp(-(CPA_m / D0)^2)                CPA küçüldükçe 1'e gider
      aciliyet  = 1                     0 <= TCPA <= T_YAKIN
                  exp(-(TCPA-T_YAKIN)/T_SONUM)        daha uzak gelecekte azalır
                  0                     TCPA < 0 (uzaklaşıyor) -> yalnızca şu anki mesafe sayılır
      boyut     = 1 + 0.3 * min(1, boy_i / 200 m)     büyük gemi daha riskli
      r_i = min(1, yakınlık * aciliyet * boyut)
  şu an yakınlık  = exp(-(mesafe_m / D_SIMDI)^2)     (TCPA ne olursa olsun, burun buruna)
  karaya oturma riski = exp(-d_sığ / D_KARA)          d_sığ: kara ya da DRVAL2 <= 10 m alana mesafe
  toplam = 100 * (1 - (1 - max r_i) * (1 - kara))     bağımsız olayların "en az biri" olasılığı gibi
Eşikler: >= 70 ALARM (kırmızı), >= 40 UYARI (sarı).
Parametreler gerçek geçişlerdeki CPA dağılımına göre ayarlanabilir (veri analizi slaytı).
"""
import numpy as np

D0 = 150.0          # m, CPA ölçeği (Boğaz'da 300 m CPA olağan)
D_SIMDI = 100.0     # m, şu anki mesafe ölçeği
T_YAKIN = 180.0     # sn, bu süre içindeki yaklaşma tam acil
T_SONUM = 300.0     # sn
D_KARA = 80.0       # m
ALARM, UYARI = 70.0, 40.0


def gemi_riskleri(cpa_nm, tcpa_sn, mesafe_m, boy_m):
    cpa_m = np.asarray(cpa_nm, float) * 1852.0
    tcpa = np.asarray(tcpa_sn, float)
    yakin = np.exp(-(cpa_m / D0) ** 2)
    aciliyet = np.where(tcpa < 0, 0.0,
                        np.where(tcpa <= T_YAKIN, 1.0, np.exp(-(tcpa - T_YAKIN) / T_SONUM)))
    boy = np.nan_to_num(np.asarray(boy_m, float), nan=50.0)
    boyut = 1.0 + 0.3 * np.minimum(1.0, boy / 200.0)
    simdi = np.exp(-(np.asarray(mesafe_m, float) / D_SIMDI) ** 2)
    return np.minimum(1.0, np.maximum(yakin * aciliyet, simdi) * boyut)


def toplam_risk(gemi_r, sig_mesafe_m):
    carpisma = float(np.max(gemi_r)) if len(gemi_r) else 0.0
    kara = float(np.exp(-max(sig_mesafe_m, 0.0) / D_KARA))
    return 100.0 * (1.0 - (1.0 - carpisma) * (1.0 - kara)), carpisma, kara


def seviye(skor):
    return "ALARM" if skor >= ALARM else ("UYARI" if skor >= UYARI else "NORMAL")
