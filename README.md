# ClassifierKit - AutoML & Data Analysis Platform

## Proje Hakkında
Bu proje, kullanıcıların CSV formatındaki verilerini yükleyerek herhangi bir kod yazmadan otomatik makine öğrenmesi (AutoML) süreçlerini işletmelerini sağlayan web tabanlı bir uygulamadır. Flask altyapısı ve PyCaret kütüphanesi kullanılarak geliştirilmiştir. Özellikle sınıflandırma (classification) problemleri için optimize edilmiştir.

## Not
Sadece sınıflandırma için optimize edilmesinin sebebi regresyon modelleri detaylı veri mühendisliği bilgisi gerektirdiği için regresyon tahminleri çok hatalı çıkabileceğini düşündüğüm için projeyi sadece sınıflandırma için optimize hale getirdim.

## Projenin Amacı
Bu proje, veri bilimi ve makine öğrenmesi alanındaki yetkinliklerimi geliştirmek, güncel teknolojileri ve kütüphaneleri (PyCaret, Flask vb.) gerçek bir senaryoda deneyimlemek amacıyla geliştirilmiştir. Temel hedefi; karmaşık modelleme süreçlerini basitleştirerek, veri bilimine yeni başlayanların verileri için en doğru sınıflandırma modelini seçmelerine ve analiz etmelerine rehberlik etmektir.

## Özellikler
- **Kolay Veri Yükleme:** Kullanıcı dostu arayüz ile CSV dosyalarınızı hızlıca yükleyin.
- **Otomatik Veri Analizi (EDA):** Veri setiniz yüklendiğinde otomatik olarak keşifsel veri analizi yapılır ve aşağıdaki grafikler oluşturulur:
  - Korelasyon Matrisi (Correlation Heatmap)
  - Değişkenler Arası İlişki Grafiği (Pairplot)
  - Aykırı Değer Analizi (Boxplots)
- **AutoML Entegrasyonu:** PyCaret gücüyle birden fazla makine öğrenmesi modelini (Logistic Regression, Random Forest, SVM, vb.) otomatik olarak eğitir ve karşılaştırır.
- **Detaylı Liderlik Tablosu:** Modelleri Doğruluk (Accuracy), F1 Skoru, Kappa değeri ve Eğitim Süresine (TT) göre sıralar.
- **Model İndirme:** Eğitim sonucunda en başarılı bulunan modeli tek tıkla `.pkl` formatında bilgisayarınıza indirebilirsiniz.
- **Gelişmiş Görselleştirmeler:** 
  - Özellik Önem Düzeyleri (Feature Importance)
  - Hedef Değişken Dağılımı (Gerçek vs Tahmin)


## Kullanım Adımları

1. **Veri Yükleme:** Ana sayfadaki yükleme alanını kullanarak veri setinizi (.csv) yükleyin.
2. **Konfigürasyon:** 
   - **Hedef Kolon (Target Column):** Tahmin etmek istediğiniz sütunu seçin.
   - **Gereksiz Kolonlar:** Eğitim öncesi çıkarılmasını istediğiniz sütunları listeden seçin.
   - **Grafik Oluştur:** Detaylı analiz grafiklerini görmek istiyorsanız bu seçeneği işaretleyin.
3. **Analiz:** "Analizi Başlat" butonuna tıklayın. İşlem veri boyutuna göre biraz zaman alabilir.
4. **Sonuçlar:** İşlem bittiğinde en iyi modeli, performans metriklerini ve oluşturulan grafikleri inceleyin.
5. **İndirme:** "En İyi Modeli İndir" butonu ile modeli kaydedin.

## Teknoloji Yığını
- **Backend:** Python, Flask
- **AutoML:** PyCaret
- **Veri İşleme:** Pandas, NumPy
- **Görselleştirme:** Seaborn, Matplotlib
- **Frontend:** HTML, CSS, JavaScript

