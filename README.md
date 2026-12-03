# Ocean_Engineering_AIS_Anomaly_Manuscript: Liman Yaklaşım Sularında AIS Tabanlı Denizcilik Anomali Tespiti İçin Seyir Kesimi Bağlamının Katkısının Ölçülmesi

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Target Journal](https://img.shields.io/badge/Journal-Ocean%20Engineering%20(Elsevier)-orange.svg)](paper/Ocean_Engineering_AIS_Anomaly_Manuscript.pdf)
[![Dataset](https://img.shields.io/badge/Data-NOAA%20AccessAIS%20(San%20Pedro%20Bay)-0077b6.svg)](data/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Governance](https://img.shields.io/badge/MTA--AI-Standard%20Wireframe-success.svg)](paper/)
[![Status](https://img.shields.io/badge/Status-Reproducible%20Research-brightgreen.svg)]()

**San Pedro Bay liman yaklaşım sularında aynı Isolation Forest algoritması üzerinde yapılan kontrollü ablasyonla, seyir kesimi bağlamının AIS anomali tespitinde PR-AUC'yi +0.2317 artırdığı ve görülmemiş gemilerde kılavuz/iç liman yanlış alarmlarını %92.5 azalttığı kanıtlanmıştır.**

Bu çalışma, Los Angeles ve Long Beach limanlarına (San Pedro Bay) yaklaşan ticari kargo gemilerinin gerçek NOAA AccessAIS yörüngelerini (Ekim 2024; 4.449.920 ham kayıt, 651 geçerli geçiş, 280 gemi) kullanarak bağlamdan bağımsız modellerin (GST, G-IF) kılavuz alma yavaşlaması ve dalgakıran dönüşü gibi olağan manevralarda ürettiği yüksek yanlış alarm sorununu ele almaktadır. Algoritmik karmaşıklığı karıştırmadan bağlam bilgisinin nedensel katkısını izole etmek için özdeş Isolation Forest hiperparametreleri ($T=250$, $\psi=512$) üzerinde radyal hız tabanlı 8 seyir kesimi (4 radyal bölge $\times$ giriş/çıkış) ve yönlü nakliye şeridi merkez çizgileriyle koşullandırılmış SC-IF modeli, hem kontrollü bozulum testinde hem de eğitimde hiç görülmemiş 79 geminin gerçek AIS seyirlerinde ayrı ayrı değerlendirilmiştir.

![San Pedro Bay Gerçek AIS VTS Canlı Anomali Tespiti](assets/demo.gif)
*Şekil 1: Ekim 21–31, 2024 döneminde eğitimde görülmemiş gerçek kargo gemileri üzerinde canlı VTS anomali skorlaması — (Sahne 1) HEROIC ACE (MMSI 352915000) olağan iç liman dönüşünde G-IF 12 yanlış alarm üretirken SC-IF 0 alarm ile sakin kalır; (Sahne 2) SEASPAN EMERALD (MMSI 477207700) koridor dışı 9.80 km sürüklenme/bekleme sırasında SC-IF tarafından kesintisiz takip edilir.*

---

## Özet

| Parametre / Alan | Açıklama |
| :--- | :--- |
| **Problem** | Açık deniz TSS şeritlerinden kılavuz alma ve dar dalgakıran girişlerine geçerken gemi hız/dönüş kinematiğinin keskin biçimde değişmesi (mekânsal durağan-olmayış) nedeniyle bağlamdan bağımsız AIS anomali dedektörlerinin VTS operatörlerinde alarm yorgunluğu oluşturan yüksek yanlış alarm üretmesi. |
| **Yöntem** | Dalgakıran kapılarına göre 5 dakikalık radyal hızla ($\mathrm{d}\tilde{d}_{\text{gate}}/\mathrm{d}t$) giriş/çıkış ayrımı, yönlü yay-uzunluğu $K$-means ($K=5$) şerit merkez çizgileri, yönlü uzamsal $k$-NN ($k=35$) hız normları ve özdeş Isolation Forest üzerinde kontrollü ablasyon (**GST**, **G-IF**, **SC-IF**, **SC-IF + Inner VSR Cap**, **C-LSTM-AE**); gemi-ayrık (MMSI-disjoint) doğrulama setinde dondurulmuş eşikler ($\alpha \in \{1.0\%, 2.5\%, 5.0\%\}$) ve açık AIS sinyal boşluğu ($>300\text{ s}$) işaretlemesi. |
| **Simülasyon / donanım** | Gerçek NOAA MarineCadastre AccessAIS arşivi (San Pedro Bay, $33.45^\circ\text{–}33.80^\circ\text{N}$, $118.50^\circ\text{–}118.05^\circ\text{W}$, Ekim 2024; Kargo AIS 70–79, %100 Class A) + 4 anomali türü $\times$ 3 şiddet kontrollü sentetik bozulum test düzeneği; CPU üzerinde `0.66 s` eğitim ve pencere başına `0.01 ms` çıkarım gecikmesi. |
| **Makale** | [`paper/Ocean_Engineering_AIS_Anomaly_Manuscript.pdf`](paper/Ocean_Engineering_AIS_Anomaly_Manuscript.pdf) (*Quantifying the Contribution of Port-Approach Segment Context to AIS-Based Maritime Anomaly Detection: A Controlled Isolation Forest Ablation in San Pedro Bay*, Hedef Dergi: *Ocean Engineering* — Elsevier, 28 sayfa, 40 doğrulanmış LTWA atıf, 11 tablo, 8 şekil). |

### Sistem mimarisi

Aşağıdaki mimari diyagram; ham NOAA AccessAIS verisinin temizlenmesinden 60 saniyelik yeniden örnekleme ve AIS boşluk işaretlemesine, radyal hız tabanlı 8 seyir kesimi modellemesine, özdeş Isolation Forest ablasyonuna, dondurulmuş doğrulama eşiği kalibrasyonuna ve ikili değerlendirme + 3 katmanlı VTS alarm önceliklendirme (triage) akışına kadar tüm hattı özetlemektedir:

![Sistem Mimarisi](assets/architecture.png)
*Şekil 2: Liman yaklaşım sularında seyir kesimi bağlamlı AIS anomali tespiti ve kontrollü Isolation Forest ablasyon mimarisi.*

---

## Seçilmiş sonuçlar

> **Önemli Metodolojik ve Alan Notu:** Kontrollü sentetik bozulum kıyaslaması (Sonuç 1 ve 2) ile gerçek etiketlenmemiş AIS hata analizi (Sonuç 3) birbirinden kesin olarak ayrı raporlanmıştır. AIS verisindeki istatistiksel bir anomali otomatik olarak yasa dışı faaliyet veya güvenlik tehdidi anlamına gelmez (örneğin *SEASPAN EMERALD* vakası rıhtım sırası/demirleme beklemesidir); benzer şekilde sentetik kıyaslama skorları gerçek olay doğrulama başarısı olarak sunulmamalıdır.

### Sonuç 1: Kontrollü Bozulum Kıyaslamasında +0.2317 PR-AUC Artışı ve %56.4 Yanlış Alarm Azalımı

Ekim 1–20 döneminden gemi-ayrık (41 görülmemiş gemi; 83 temiz + 168 bozulmuş geçiş, 32.917 pencere) kontrollü test setinde, dondurulmuş $\alpha=2.5\%$ doğrulama eşiği altında **SC-IF**, özdeş **G-IF** modeline göre PR-AUC değerini `0.4026`'dan **`0.6343`**'e (`+0.2317`, eşleştirilmiş geçiş-düzeyi bootstrap %95 GA `[+0.1928, +0.2649]`, $p<0.001$) ve F1 skorunu `0.4319`'dan **`0.5291`**'e yükseltmiştir. Aynı zamanda temiz geçişlerdeki sürekli yanlış alarm oranını `%47.0`'dan **`%20.5`**'e (`-%56.4`) düşürerek derin sıralı **C-LSTM-AE** (`0.5377` PR-AUC, `%34.9` geçiş yanlış alarmı) modelini de anlamlı biçimde ($p<0.001$) geride bırakmıştır.

![Kontrollü Test PR/ROC Eğrileri ve Şiddet Analizi](plots/sonuc_1.png)
*Şekil 3 (Makale Şekil 3): 41 test gemisinde (a) Precision–Recall eğrileri, (b) ROC eğrileri ve (c) hafif, orta ve şiddetli bozulum düzeylerine göre PR-AUC karşılaştırması.*

### Sonuç 2: 5-Tohum Özellik Grubu Ablasyonu ve İç Bölge VSR Hız Sınırı Eklentisi

Beş bağımsız rastgele tohum ($\{42, 101, 202, 303, 404\}$) üzerinden yapılan kontrollü özellik grubu ablasyonu, rota bağlamının (`0.3988 -> 0.5112`) ve hız/kinematik bağlamının (`0.6493`) birbirini tamamladığını, ikisinin birleşiminin (`SC-IF Full`) gerçek verideki iç/kılavuz bölgesi (Z1+Z2) alarmlarını `51.2`'den **`4.0`**'a (`-%92.2`) düşürdüğünü göstermiştir. Dalgakıran içindeki VSR hız sınırı ($4.89\text{ m/s}$ / $9.5\text{ kn}$) özelliğinin eklenmesi (**SC-IF + Inner VSR Cap**), Z2 çıkış hızlanma varyansından kaynaklanan iç-bölge aşırı hız kör noktasını kapatarak bu sınıfta PR-AUC'yi **+%38.2** (`0.1668 -> 0.2305`) ve genel PR-AUC'yi **`0.6431 ± 0.0027`** düzeyine taşımıştır.

![5-Tohum Özellik Grubu Ablasyonu](plots/sonuc_2.png)
*Şekil 4 (Makale Şekil 5): Özdeş Isolation Forest üzerinde 5-tohum özellik grubu ablasyonu: (a) genel kontrollü test PR-AUC (ortalama ± SS); (b) 157 gerçek geçişte toplam ve Z1+Z2 alarm azalımı ile rota/aşırı hız hassasiyeti.*

### Sonuç 3: Görülmemiş 79 Geminin Gerçek AIS Seyirlerinde %92.5 İç/Kılavuz ve %96.3 Kılavuz Yavaşlama Yanlış Alarm Azalımı

Ekim 21–31 döneminde eğitimde hiç görülmemiş **79 kargo gemisinin** 157 gerçek, bozulmamış geçişinde (22.116 pencere) dondurulmuş $\alpha=2.5\%$ eşikleriyle yapılan hata analizinde **SC-IF**, sürekli alarm epizotlarını `76`'dan **`31`**'e (`-%59.2`), iç dalgakıran ve kılavuz alma bölgelerindeki (Z1+Z2) alarmları `53`'ten **`4`**'e (**`-%92.5`**; muhafazakâr $\alpha=1.0\%$ bütçesinde **sıfıra (`0`)**) ve olağan kılavuz alma yavaşlaması kaynaklı yanlış alarmları `27`'den **`1`**'e (**`-%96.3`**) indirmiştir. Ayrıca `ais_gap_max_sec > 300 s` kalite bayrağı, *ONE BLUE JAY* (18 dakikalık / 1.080 s AIS kesintisi) gibi alıcı-verici boşluklarını gemi manevrasından şeffaf biçimde ayırmıştır.

![Gerçek Veri Hata Analizi ve Neden Ayrıştırması](plots/sonuc_3.png)
*Şekil 5 (Makale Şekil 7): Eğitimde görülmemiş 79 kargo gemisinin gerçek AIS verisinde (a) yaklaşım bölgesine (Z1–Z4) göre sürekli alarm epizotları; (b) operasyonel neden ayrıştırması.*

---

## Kurulum

### Gereksinimler
- Python `3.10+`
- Temel kütüphaneler: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `Pillow`, `torch`, `python-docx`, `PyYAML`

### Kurulum Adımları

```bash
git clone https://github.com/ardacanakci16-web/Ocean_Engineering_AIS_Anomaly_Manuscript.git
cd Ocean_Engineering_AIS_Anomaly_Manuscript
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ortam ve depo varlıklarını doğrulamak için:

```bash
python scripts/check_install.py
```

---

## Kullanım

Ham 419 MB'lık NOAA AccessAIS dosyasını indirmeden, doğrulanmış deney tablolarından (`data/`) makalenin tüm ana sonuçlarını anında doğrulamak için:

```bash
python scripts/reproduce_summary.py
```

### Beklenen Çıktı

```text
==============================================================================
SAN PEDRO BAY PORT-APPROACH AIS ANOMALY DETECTION — VERIFIED SUMMARY
==============================================================================
Pilot Region : San Pedro Bay (POLA/POLB), Oct 1-31, 2024 (Cargo AIS 70-79)
Dataset Split: Train=294 pass (130 ships) | Val=51+157 | Test=83+168 | Future=157 (79 unseen)
------------------------------------------------------------------------------

[Table 5] Controlled Perturbation Test (Frozen Val alpha = 2.5%):
                         model  precision  recall     f1  pr_auc  roc_auc  fpr_window_pct  fa_passage_rate
            GST (Global Stat.)     0.3793  0.2246 0.2821  0.3110   0.8345            2.89           0.4217
              G-IF (Global IF)     0.5244  0.3671 0.4319  0.4026   0.8836            3.00           0.4699
 SC-IF (Segment-Contextual IF)     0.6970  0.4265 0.5291  0.6343   0.9198            1.70           0.2048
C-LSTM-AE (Contextual LSTM-AE)     0.5744  0.4421 0.4997  0.5377   0.9103            2.27           0.3494

[Table 7] 5-Seed Identical Isolation Forest Feature-Group Ablation:
                               variant  n_features  pr_auc_mean  pr_auc_std  f1_mean  inner_overspeed_pr_auc  real_ep_mean  real_z12_ep_mean
           G-IF (Global Features Only)          11       0.3988      0.0067   0.4055                  0.1627          71.6              51.2
            SC-IF (Route Context Only)          12       0.5112      0.0036   0.4784                  0.1659          53.8              25.2
SC-IF (Speed & Kinematic Context Only)          11       0.6493      0.0050   0.5662                  0.2313          39.6              15.8
          SC-IF (Full Segment Context)          13       0.6355      0.0037   0.5402                  0.1668          30.4               4.0
           SC-IF + Inner VSR Speed-Cap          14       0.6431      0.0027   0.5518                  0.2305          33.8               7.4

[Table 10] Real-Data Error Analysis on 79 Unseen Cargo Vessels (Oct 21-31, alpha = 2.5%):
                         model  sustained_episodes  episodes_per_100_passages  ep_zone1_inner  ep_zone2_pilot  pilot_or_gate_deceleration  ais_gap_artifact
            GST (Global Stat.)                  67                       42.7              26              33                          38                 6
              G-IF (Global IF)                  76                       48.4              29              24                          27                10
 SC-IF (Segment-Contextual IF)                  31                       19.7               2               2                           1                 7
C-LSTM-AE (Contextual LSTM-AE)                  75                       47.8               7              12                          11                 9

[Operating Point Highlight @ Conservative Val alpha = 1.0%]:
  SC-IF Precision=0.9203 | Clean FPR=0.31% | Real Ep/100=10.2 | Real Z1+Z2 Alarms=0
==============================================================================
```

---

## Sonuçları yeniden üretme

Ham NOAA AccessAIS verisi (`data/README.md` yönergelerine göre) indirildikten sonra makaledeki tüm tablo, şekil ve belgeler aşağıdaki komutlarla uçtan uca yeniden üretilebilir:

| Hedef Çıktı | İlgili Makale Öğesi | Yeniden Üretme Komutu |
| :--- | :--- | :--- |
| Veri denetimi, 8 segment modeli, 4 dedektör, kontrollü test & gerçek hata analizi | Tablo 2, 3, 5, 6, 10, 11 | `python src/run_ais_pipeline.py` |
| 5-tohum özellik ablasyonu, VSR hız sınırı, $\alpha$ taraması & pencere $W$ duyarlılığı | Tablo 7, 8, 9 | `python src/run_additional_experiments.py` |
| Dergi kalitesinde 8 vektör/PNG şekil (300+ DPI, SI eksenli, renk körlüğü uyumlu) | Şekil 1–8 (`plots/Figure_1..8.png`) | `python src/generate_all_journal_figures.py` |
| MTA yönetişim görselleri (`demo.gif` <10 MB & `architecture.png`) | README Şekil 1 & Şekil 2 | `python scripts/generate_mta_assets.py` |
| *Ocean Engineering* uyumlu Word, PDF, ayrı Highlights ve Overleaf LaTeX paketi | `paper/` tüm teslim dosyaları | `python src/build_manuscript_docx_pdf.py` |
| Doğrulanmış özet tabloların hızlı terminal çıktısı | Tablo 5, 7, 8, 10 | `python scripts/reproduce_summary.py` |

---

## Proje yapısı

```text
Ocean_Engineering_AIS_Anomaly_Manuscript/
├── assets/
│   ├── architecture.png                                  # Uçtan uca sistem mimarisi blok şeması
│   └── demo.gif                                          # Gerçek San Pedro Bay AIS canlı VTS tekrar animasyonu (1.6 MB)
├── configs/
│   └── experiment_config.yaml                            # Bölge sınırları, 8 segment, model ve kalibrasyon parametreleri
├── data/
│   ├── README.md                                         # NOAA AccessAIS indirme ve hızlı doğrulama yönergesi
│   ├── corridor_centerlines.csv                          # Öğrenilmiş yönlü nakliye şeridi merkez çizgileri
│   ├── passages_metadata.csv                             # 651 geçerli kargo geçişi üst verisi
│   ├── pipeline_summary.json                             # Dondurulmuş eşikler ve bootstrap anlamlılık özeti
│   ├── table_ablation_5seed.csv                          # Tablo 7: 5-tohum ablasyon sonuçları
│   ├── table_fpr_budget_sensitivity.csv                  # Tablo 8: FPR bütçe taraması (1%, 2.5%, 5%)
│   ├── table_multiseed_raw.csv                           # 5-tohum ham deney kayıtları
│   ├── table_real_future_error_analysis.csv              # Tablo 10: 79 görülmemiş gemi hata analizi
│   ├── table_segment_profiles.csv                        # Tablo 3: 8 seyir kesimi kinematik profili
│   ├── table_test_by_anomaly_type.csv                    # Tablo 6a: Anomali türüne göre PR-AUC / F1
│   ├── table_test_by_severity.csv                        # Tablo 6b: Bozulum şiddetine göre PR-AUC
│   ├── table_test_overall.csv                            # Tablo 5: Genel kontrollü test kıyaslaması
│   └── table_window_sensitivity.csv                      # Tablo 9: Pencere uzunluğu W duyarlılığı
├── paper/
│   ├── Ocean_Engineering_AIS_Anomaly_Manuscript.pdf      # Tam metin makale PDF (28 sayfa, 40 atıf, Ocean Engineering uyumlu)
│   ├── Ocean_Engineering_AIS_Anomaly_Manuscript.docx     # Düzenlenebilir tek sütun Word makale
│   ├── Ocean_Engineering_Highlights.docx                 # Ayrı düzenlenebilir Highlights dosyası (5 madde, <=85 karakter)
│   ├── manuscript_ocean_engineering.tex                  # elsarticle LaTeX kaynak dosyası
│   ├── references.bib                                    # 40 doğrulanmış LTWA kısaltmalı Harvard kaynakça + [dataset]
│   ├── highlights.tex                                    # LaTeX highlights
│   ├── elsarticle-harv.bst                               # Elsevier Harvard bibliyografya stili
│   └── figures/                                          # Vektör PDF şekiller (Figure_1.pdf .. Figure_8.pdf)
├── plots/
│   ├── sonuc_1.png                                       # Seçilmiş Sonuç 1: PR/ROC & şiddet kıyaslaması
│   ├── sonuc_2.png                                       # Seçilmiş Sonuç 2: 5-tohum ablasyon & VSR hız sınırı
│   ├── sonuc_3.png                                       # Seçilmiş Sonuç 3: 79 görülmemiş gemi gerçek hata analizi
│   └── Figure_1.png .. Figure_8.png                      # Makaledeki tüm 8 şekil (300+ DPI)
├── scripts/
│   ├── check_install.py                                  # Ortam ve depo bütünlük kontrolü
│   ├── generate_mta_assets.py                            # assets/demo.gif ve assets/architecture.png üretici
│   └── reproduce_summary.py                              # Doğrulanmış makale tabloları hızlı özet scripti
├── src/
│   ├── build_manuscript_docx_pdf.py                      # Ocean Engineering DOCX/PDF/Highlights oluşturucu
│   ├── generate_all_journal_figures.py                   # Figure_1..Figure_8 yayın grafiği üretici
│   ├── run_additional_experiments.py                     # 5-tohum ablasyon, FPR ve pencere duyarlılığı deneyleri
│   └── run_ais_pipeline.py                               # Ana AIS ön işleme, segmentasyon, modelleme ve test hattı
├── .gitignore
├── LICENSE                                               # MIT Lisansı
├── README.md                                             # MTA Yapay Zeka Merkezi Yönetişim Standardı belgesi
└── requirements.txt                                      # Python bağımlılık listesi
```

---

## Atıf, lisans, iletişim

### Atıf (BibTeX)

Bu çalışmayı, deney düzeneğini veya seyir kesimi bağlamlı anomali tespiti kodlarını araştırmalarınızda kullanırsanız lütfen aşağıdaki şekilde atıfta bulununuz:

```bibtex
@misc{canakci2026aisportapproach,
  author       = {{\c{C}}anak{\c{c}}{\i}, Arda},
  title        = {Quantifying the Contribution of Port-Approach Segment Context to AIS-Based Maritime Anomaly Detection: A Controlled Isolation Forest Ablation in San Pedro Bay},
  year         = {2026},
  howpublished = {Manuscript prepared for \textit{Ocean Engineering} (Elsevier); Code and reproducible benchmark repository},
  url          = {https://github.com/ardacanakci16-web/Ocean_Engineering_AIS_Anomaly_Manuscript}
}
```

### Lisans

Bu depo [MIT Lisansı](LICENSE) altında açık kaynak olarak sunulmaktadır. Ham AIS verileri ABD Ulusal Okyanus ve Atmosfer İdaresi (NOAA) MarineCadastre AccessAIS açık veri politikası kapsamında kamu erişimine açıktır.

### İletişim

- **Yazar:** Arda Çanakçı
- **GitHub:** [@ardacanakci16-web](https://github.com/ardacanakci16-web)
- **Kurum:** MTA Yapay Zeka Merkezi / Denizcilik ve Yapay Zeka Araştırmaları, Sakarya, Türkiye
