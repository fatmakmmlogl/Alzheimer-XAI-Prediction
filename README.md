# Alzheimer XAI Project
Python 3.10+ önerilir. VS Code ile klasörü açın, terminalde:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python main.py

Varsayılan çalışma sentetik veri kullanır. Gerçek veri için:

    python main.py --csv dataset.csv --out real_results

CSV sütunları: Age, MMSE, FunctionalAssessment, ADL, MemoryComplaints, FamilyHistoryAlzheimers, Diabetes, Hypertension, BMI, Diagnosis (0/1). Her hasta tek satır olmalıdır. Gerçek veri sağlanmamıştır. Rapor yalnızca sentetik deney sonuçlarını içerir; gerçek veri çalıştırılırsa rapor ayrıca güncellenmelidir. Klinik kullanım için değildir.

Overleaf: report.tex ve results klasörünü yükleyin, report.tex ana dosya olarak seçin, pdfLaTeX ile derleyin. Rapor burada LaTeX kaynak dosyası olarak sunulmaktadır.
