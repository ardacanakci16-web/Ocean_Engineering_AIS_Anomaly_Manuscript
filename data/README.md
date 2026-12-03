# Veri Seti ve Doğrulanmış Deney Tabloları (`data/`)

Bu klasör, makalede raporlanan tüm doğrulanmış özet tabloları ve öğrenilmiş nakliye şeridi merkez çizgilerini (`corridor_centerlines.csv`, `passages_metadata.csv`, `table_*.csv`, `pipeline_summary.json`) içermektedir.

## Ham NOAA AccessAIS Verisinin İndirilmesi

Ham AIS arşivi (~419 MB, `4.449.920` satır) dosya boyutu nedeniyle Git deposuna dahil edilmemiştir. Tam deney hattını sıfırdan yeniden çalıştırmak için:

1. **Kaynak:** [NOAA MarineCadastre AccessAIS](https://marinecadastre.gov/accessais/)
2. **Coğrafi Sınır (San Pedro Bay — POLA/POLB):**
   - Enlem: `33.45°N – 33.80°N`
   - Boylam: `118.50°W – 118.05°W` (`-118.50°E` – `-118.05°E`)
3. **Tarih Aralığı:** `2024-10-01` – `2024-10-31` (Ekim 2024, 1 takvim ayı)
4. İndirilen CSV dosyasını `data/1495888.csv` olarak kaydedin (veya `src/run_ais_pipeline.py` içindeki `RAW_CSV` yolunu güncelleyin).

## Hızlı Doğrulama (Ham Veri İndirmeden)

Makaledeki tüm ana metrikleri ve tabloları doğrudan `data/` içindeki doğrulanmış CSV dosyalarından doğrulamak için:

```bash
python scripts/reproduce_summary.py
```
