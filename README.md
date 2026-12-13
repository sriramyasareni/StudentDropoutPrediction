# Student Dropout Predictor (Streamlit)

CatBoost model from `D20_Student_Dropout_Prediction.ipynb`
(Accuracy 0.8455 · F1 0.843 · ROC-AUC 0.908 on the held-out 20% test set).

Folder contents
- `app.py` – the web app (single-student form + batch CSV upload)
- `dropout_predictor.pkl` – your trained model (plus IQR capping limits added for inference)
- `sample_batch.csv` – example file for the Batch tab
- `train.py` – retrains from `student_dropout.csv` if you ever need a fresh pickle
- `requirements.txt`, `Dockerfile`

## Run locally
    pip install -r requirements.txt
    streamlit run app.py          # opens http://localhost:8501

## Deploy – recommended order
1. **Streamlit Community Cloud** (free, ~5 min, best fit)
   - Create a GitHub repo, upload everything in this folder.
   - share.streamlit.io -> New app -> pick repo, branch `main`, file `app.py` -> Deploy.
   - You get a public URL like `https://yourname-dropout.streamlit.app`.
2. **Hugging Face Spaces** (free, good for ML portfolios)
   - New Space -> SDK: Streamlit (or Docker using the included Dockerfile).
   - Upload the files; it builds and serves automatically.
3. **Render** (free tier sleeps when idle; paid stays on)
   - New Web Service from your GitHub repo, Runtime: Docker (uses the Dockerfile).
4. **Railway / Google Cloud Run / AWS App Runner / Azure App Service**
   - Use the Dockerfile; set port 8501. Pick these for production, custom domains, scaling.

## Notes
- Model was trained on UNSCALED features, so the app does not apply the scaler.
- Encodings: gender Female=0/Male=1; marital Divorced=0, Married=1, Single=2, Widowed=3.
- Pinned `scikit-learn==1.6.1` because the pickle was created with that version.
- Strongest drivers in the model: debtor status, fees up to date, scholarship, failed courses, age.
- Recall for dropouts is ~0.71: use as a screening aid, not an automatic decision.
