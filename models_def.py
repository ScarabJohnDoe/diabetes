"""
models_def.py
=============
Import helper agar joblib.load() bisa menemukan kelas model.
Model sekarang menggunakan sklearn — file ini hanya memastikan
semua kelas diimpor ke namespace saat app.py dijalankan.
"""
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:
    pass  # XGBoost tidak tersedia (misal: libomp belum terinstall di Mac)
