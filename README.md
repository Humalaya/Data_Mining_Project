# B · Strict · RQ1

ZIP'i ayrı bir yere aç. VS Code'da B_Final klasörünü açıp notebooks/B_RQ1_Final.ipynb için mevcut B_Strict/.venv/bin/python ortamını seç. MODE='view' ile Run All çalıştır. Kaydedilmiş Mac sonuçları kullanılır ve yeniden eğitim başlamaz. Aynı kernel içinde iki sürümü karıştırmamak için klasör değiştirirken kernel'i yeniden başlat.

Yeni bir ortam gerekirse Python 3.12 ile aşağıdaki adımları uygula.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_train.txt
```

## Kaynaklar ve kontroller

- tables/rerun_folds.csv ve rerun_results.csv Mac üzerindeki çalıştırmanın orijinal dosyalarıdır. 10 tam set ve 3 × 4 yöntem × 4 boyut = 48 azaltılmış deney, toplam 58 × 5 kat. Alt küme için nihai on model ile ekibin beş modellik taramasında ortak olan SVM, lojistik regresyon ve XGBoost kullanıldı.
- scripts/audit.py ortalama, örnek standart sapma ve hata sayılarını doğrular. comparison.csv Mac eksi ekip farklarını içerir. Ekip değerleri dört basamaklıdır. En büyük mutlak CA farkı tam Random Forest modelinde 0,189 yüzde puan. Recall farkı aynı modelde 1,897 yüzde puan. Sebebi belirlenmedi.
- paired_SVM.csv her katta 50 değişkenli SVM ile 132 değişkenli SVM doğruluğunu karşılaştırır. confusion_counts.csv katlardaki sınıf toplamları, recall ve specificity üzerinden hesaplanır. AUC için bireysel skor gerekir.
- scripts/B_figures.py Mac doğruluk, RQ1 ve hata matrisi grafiklerini üretir. LightGBM SHAP grafiğini ekip tablosundan çizer. scripts/roc_check.py aynı katlarda 5 modeli tekrar eğitip B_ROC.png ve roc_check.csv üretir. Bu 25 ek kat eğitimi Mac üzerinde yapılan 290 çalıştırmadan ayrıdır.
- scripts/B_strict.py --all isteğe bağlı yeniden eğitim için new_run_folds.csv ve new_run_results.csv yazar. Orijinal sonuçların üzerine yazmaz. Yeni çalışma rapora otomatik aktarılmaz.
- scripts/documents.py bu sabit analiz için DOCX ve PPTX oluşturur. Ek paketler python-docx ve python-pptx. Metindeki sayılar bu Mac çalıştırmasına özgüdür. PDF, DOCX üzerinden dışa aktarıldı.
- Ekip kaynakları https://github.com/Humalaya/Data_Mining_Project/tree/02f53112db227a5faa187a598a6780c0f3e34f68 . Ortak preprocess.py, işlenmiş strict girdileri, katlar, seçim listeleri, denetim ve karşılaştırma tabloları bu sürümden. B_strict.py ekipteki 03 ve 06a kodlarından uyarlandı.
- D'nin kümeleme değerlendirmesi ayrı. GitHub'a otomatik yükleme yapılmadı. Ortak projeye eklerken mevcut verileri tekrar yükleme. AI beyan taslağını ekibin gerçek kullanımıyla tamamla.
