# Alfa2 Asistan — Kullanım Kılavuzu

Bu proje tamamen kendi klasörü içine izole olarak kurulmuştur (imzalı Python 3.11.9, RTX 3070 CUDA YOLOv8 modelleri ve Windows 11 yerleşik Türkçe OCR işçisi dahil).

---

## 1. Başlatma (CMD Penceresi Açılmadan)

* Masaüstündeki veya proje klasöründeki **`Alfa2 Asistan.lnk`** kısayoluna çift tıklayın.
* Kısayol doğrudan imzalı `pythonw.exe` ile çalıştığından açılışta **CMD ekranı açılıp kapanmaz**.

---

## 2. Arayüz Kullanımı

* **Sol Taraf:**
  * Üstte durum / alarm şeridi (alarm çalarken tıklayarak da susturulabilir).
  * Canlı önizleme (`640x360`) ve altında tek satır özet bilgi (`Durum • Konum • HP • FPS`).
  * Kontroller: **`BAŞLAT (Num7)`**, **`DURDUR (Num8)`**, **`İZLE (F10)`**.
  * Belirgin alarm kontrolleri: **`ALARMI SUSTUR (Num8)`**, **`ALARM SESİ: AÇIK / KAPALI`**, **`Ses Testi`**.
* **Sağ Taraf:**
  * **Oyun Penceresi** seçici ve **`Yenile`** butonu.
  * Sadece **2 büyük mod butonu**:
    * **`METİN TAŞI MODU`:** Yakındaki taşı önceliklendirir (3 kademe mesafe), durup taze kareden tıklar, oyun içi `M` büyük haritasını 1 kez okuyup nehir/köprü/dağ engellerinden kaçınır.
    * **`CANAVAR KESME MODU`:** Altındaki 2 alt seçenekten birini seçebilirsiniz:
      * **`SABİT`:** Oto-Pelerin için; hareket etmez, tıklamaz, at üstünde sürekli `Space` basar.
      * **`SERBEST`:** Yakındaki slota gider, temas edip ölene kadar `Space` ile keser, ölünce bırakır.

Tüm teknik ayarlar (HP bar kilidi, hedef isim doğrulama, uzak ufuk tarama, harita/atlas okuma, su engeli, oto-pot, toplama `Z`, `Q/E` kamera, `W` yürüme) uygulama içinde varsayılan olarak en uygun değerlerde açıktır.

---

## 3. Kısayollar ve Güvenlik

* **`NumLock 7`:** Otomasyonu başlat / devam et.
* **`NumLock 8`:** Her yerden durdur ve çalan alarmı sustur (25 sn sessiz).
* **`F10`:** Sadece İzle (tıklama yapmaz).
* **Acil Durdurma (Failsafe):** Fareyi ekranın sol üst köşesine `(0, 0)` götürün.
* **Bot Kontrol / Doğrulama Alarmı:** Uygulama doğrulama bulmacalarını **asla otomatik çözmez veya tıklamaz.** 3 katmanlı koruma (merkezi koyu pencere tespiti, şablon eşleşmesi, genişletilmiş Türkçe OCR + alt sistem mesajı) pencereyi algıladığında durur, bellek içi WAV siren çalar ve görüntüyü `captures\alerts\` klasörüne kaydeder.

---

## Uyarı

Üçüncü parti otomasyon yazılımları çoğu oyun sunucusunun kurallarına aykırıdır ve hesap cezasına (ban) yol açabilir. Kullanım sorumluluğu kullanıcıya aittir.
