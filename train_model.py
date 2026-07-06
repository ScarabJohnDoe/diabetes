"""
train_model.py — Pipeline Pelatihan Model Prediksi Risiko Diabetes
==================================================================
Dataset yang digunakan:
  1. diabetes_prediction_dataset.csv  — 100.000 sampel (primer)
     Kaggle / Mustafa Gürkan Uçar (2023)
     Variabel: age, gender, hypertension, heart_disease, smoking_history,
               bmi, HbA1c_level, blood_glucose_level

  2. diabetes.csv (Pima Indians)      — 768 sampel (augmentasi)
     UCI Machine Learning Repository / NIDDK (National Institute of
     Diabetes and Digestive and Kidney Diseases)
     Smith et al. (1988). Using the ADAP learning algorithm to forecast
     the onset of diabetes mellitus. Proc. SCAI 1988, pp. 261-265.
     Variabel: Pregnancies, Glucose, BloodPressure, SkinThickness,
               Insulin, BMI, DiabetesPedigreeFunction, Age

  3. diabetes_risk.csv (UCI 529)      — 520 sampel (model gejala)
     Islam, M.M.F., et al. (2020). Likelihood prediction of diabetes
     at early stage. Springer. DOI: 10.1007/978-981-13-8798-2_12
     Variabel: 14 gejala klinis (poliuria, polidipsia, dll.)

Model yang dibandingkan:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost (jika tersedia)

Output:
  models/model_klinis.pkl      — model utama (100K + Pima)
  models/model_gejala.pkl      — model gejala (UCI 529)
  models/metadata.json         — metadata & metrik semua model
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT  = os.path.join(BASE_DIR, "..")          # folder Latihan/
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# FUNGSI EVALUASI
# ─────────────────────────────────────────────
def evaluate(name, model, X_te, y_te):
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
    return {
        "Accuracy":    accuracy_score(y_te, y_pred),
        "Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0,
        "Precision":   precision_score(y_te, y_pred, zero_division=0),
        "Recall":      recall_score(y_te, y_pred, zero_division=0),
        "F1-Score":    f1_score(y_te, y_pred, zero_division=0),
        "ROC-AUC":     roc_auc_score(y_te, y_prob),
    }

def composite_score(metrics):
    return 0.35 * metrics["ROC-AUC"] + 0.35 * metrics["F1-Score"] + 0.30 * metrics["Sensitivity"]

def plot_results(best_model, X_te, y_te, name, prefix):
    y_pred = best_model.predict(X_te)
    y_prob = best_model.predict_proba(X_te)[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(y_te, y_prob, ax=axes[0], name=name)
    axes[0].plot([0,1],[0,1],"k--",lw=0.8)
    axes[0].set_title(f"ROC Curve — {name}\nAUC={roc_auc_score(y_te,y_prob):.3f}")
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, ax=axes[1],
        display_labels=["Tidak Berisiko","Berisiko"], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(DATA_DIR, f"{prefix}_roc_cm.png"), dpi=100, bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# ██  BAGIAN 1: MODEL KLINIS
# ██  Dataset: 100K Clinical + Pima Indians
# ═══════════════════════════════════════════════════════════════
print("\n" + "█"*60)
print("  BAGIAN 1: MODEL KLINIS (100K + Pima Indians)")
print("█"*60)

# ─── 1a. Muat dataset 100K ───────────────────────────────────
PATH_100K = os.path.join(DATA_ROOT, "diabetes_prediction_cleaned.csv")
PATH_PIMA  = os.path.join(DATA_ROOT, "diabetes_cleaned.csv")

print("\n[1a] Memuat diabetes_prediction_cleaned.csv (94K)...")
df100 = pd.read_csv(PATH_100K)
print(f"     Shape: {df100.shape}")

# Encode kategorik
gender_map  = {"Male": 1, "Female": 0}
smoking_map = {"never": 0, "former": 1, "current": 2, "ever": 1, "not current": 0}
df100["gender"]          = df100["gender"].map(gender_map).fillna(0).astype(int)
df100["smoking_history"] = df100["smoking_history"].map(smoking_map).fillna(0).astype(int)

FEAT_100K = ["gender","age","hypertension","heart_disease","smoking_history",
             "bmi","HbA1c_level","blood_glucose_level"]
TARGET_100K = "diabetes"

print(f"     Prevalensi diabetes: {df100[TARGET_100K].mean()*100:.1f}%")

# ─── 1b. Muat dataset Pima Indians ───────────────────────────
print("\n[1b] Memuat Pima Indians diabetes_cleaned.csv (768 sampel)...")
dfpima = pd.read_csv(PATH_PIMA)
print(f"     Shape: {dfpima.shape}")
# Dataset sudah dibersihkan (zero-imputation sudah dilakukan oleh user)

# Harmonisasi Pima → format 100K (kolom yang tersedia)
# Pima punya: Glucose → blood_glucose_level, BMI, Age, BloodPressure (→ hypertension proxy)
dfpima_mapped = pd.DataFrame({
    "gender":              0,                                          # Pima = perempuan semua
    "age":                 dfpima["Age"],
    "hypertension":        (dfpima["BloodPressure"] > 90).astype(int),
    "heart_disease":       0,
    "smoking_history":     0,
    "bmi":                 dfpima["BMI"],
    "HbA1c_level":         (dfpima["Glucose"] / 28.7 + 2.15).round(1), # estimasi HbA1c dari glukosa
    "blood_glucose_level": dfpima["Glucose"],
    "diabetes":            dfpima["Outcome"],
})
print(f"     Pima dipetakan ke format klinis: {dfpima_mapped.shape}")

# ─── 1c. Gabungkan dataset ───────────────────────────────────
print("\n[1c] Menggabungkan 100K + Pima Indians...")
df_klinis = pd.concat([df100[FEAT_100K + [TARGET_100K]], dfpima_mapped], ignore_index=True)
df_klinis  = df_klinis.dropna().reset_index(drop=True)
print(f"     Total gabungan: {df_klinis.shape[0]:,} baris")
print(f"     Prevalensi diabetes: {df_klinis['diabetes'].mean()*100:.1f}%")

# ─── 1d. EDA Klinis ──────────────────────────────────────────
print("\n[1d] Membuat plot EDA klinis...")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(FEAT_100K):
    grp0 = df_klinis[df_klinis.diabetes==0][col]
    grp1 = df_klinis[df_klinis.diabetes==1][col]
    if df_klinis[col].nunique() <= 5:
        ct = df_klinis.groupby([col,"diabetes"]).size().unstack(fill_value=0)
        ct.plot(kind="bar", ax=axes[i], color=["#42A5F5","#EF5350"],
                legend=(i==0), edgecolor="white")
    else:
        axes[i].hist(grp0, bins=30, alpha=0.6, color="#42A5F5", label="Tidak Berisiko", density=True)
        axes[i].hist(grp1, bins=30, alpha=0.6, color="#EF5350", label="Berisiko", density=True)
    axes[i].set_title(col, fontsize=9)
    axes[i].tick_params(labelsize=7)
plt.suptitle("Distribusi Fitur Klinis — Berisiko vs Tidak Berisiko", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "eda_klinis.png"), dpi=100, bbox_inches="tight")
plt.close()
print("     Tersimpan: data/eda_klinis.png")

# Heatmap korelasi
plt.figure(figsize=(9, 7))
corr = df_klinis[FEAT_100K + ["diabetes"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5)
plt.title("Matriks Korelasi — Fitur Klinis")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "korelasi_klinis.png"), dpi=100, bbox_inches="tight")
plt.close()

# ─── 1e. Split data ──────────────────────────────────────────
print("\n[1e] Split data 80:20 (stratified)...")
X_k = df_klinis[FEAT_100K].values
y_k = df_klinis["diabetes"].values
X_tr_k, X_te_k, y_tr_k, y_te_k = train_test_split(X_k, y_k, test_size=0.2,
                                                     random_state=42, stratify=y_k)
print(f"     Train: {len(X_tr_k):,} | Test: {len(X_te_k):,}")

# ─── 1f. Definisi model klinis ───────────────────────────────
print("\n[1f] Melatih dan membandingkan model...")

# Cek XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("     ⚠ XGBoost tidak tersedia, gunakan sklearn saja.")

models_k = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=10,
                                        min_samples_leaf=5, random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                             learning_rate=0.1, random_state=42))
    ]),
}
if HAS_XGB:
    models_k["XGBoost"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                               use_label_encoder=False, eval_metric="logloss",
                               random_state=42, verbosity=0, n_jobs=-1))
    ])

print(f"\n     {'Model':<22} {'Acc':>6} {'Sens':>6} {'Spec':>6} {'F1':>6} {'AUC':>6} {'Compo':>7}")
print("     " + "-"*60)

results_k = {}
trained_k = {}
for name, model in models_k.items():
    print(f"     Melatih {name}...", end=" ", flush=True)
    model.fit(X_tr_k, y_tr_k)
    m = evaluate(name, model, X_te_k, y_te_k)
    results_k[name] = m
    trained_k[name] = model
    cs = composite_score(m)
    print(f"Acc={m['Accuracy']:.3f} Sens={m['Sensitivity']:.3f} "
          f"Spec={m['Specificity']:.3f} F1={m['F1-Score']:.3f} "
          f"AUC={m['ROC-AUC']:.3f} Compo={cs:.3f}")

# Pilih terbaik
best_name_k = max(results_k, key=lambda n: composite_score(results_k[n]))
best_model_k = trained_k[best_name_k]
print(f"\n  ✅ Model klinis terpilih: {best_name_k}")

# Feature importance
clf_k = best_model_k.named_steps["clf"]
if hasattr(clf_k, "feature_importances_"):
    fi_k = dict(zip(FEAT_100K, clf_k.feature_importances_.tolist()))
elif hasattr(clf_k, "coef_"):
    fi_k = dict(zip(FEAT_100K, np.abs(clf_k.coef_[0]).tolist()))
else:
    fi_k = {f: 1/len(FEAT_100K) for f in FEAT_100K}

# Plot feature importance klinis
sorted_fi_k = sorted(fi_k.items(), key=lambda x: x[1], reverse=True)
plt.figure(figsize=(9, 5))
feats_k = [f for f,_ in sorted_fi_k]
vals_k  = [v for _,v in sorted_fi_k]
colors_k = ["#EF5350" if v > np.mean(vals_k) else "#42A5F5" for v in vals_k]
plt.barh(feats_k[::-1], vals_k[::-1], color=colors_k[::-1])
plt.xlabel("Feature Importance")
plt.title(f"Feature Importance Klinis — {best_name_k}")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "fi_klinis.png"), dpi=100, bbox_inches="tight")
plt.close()

# ROC + CM plot
plot_results(best_model_k, X_te_k, y_te_k, best_name_k, "klinis")

# Cross-validation 5-fold
print(f"\n[1g] Cross-validation 5-fold ({best_name_k})...")
cv_auc = cross_val_score(best_model_k, X_k, y_k, cv=5, scoring="roc_auc", n_jobs=-1)
cv_f1  = cross_val_score(best_model_k, X_k, y_k, cv=5, scoring="f1",      n_jobs=-1)
print(f"     AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")
print(f"     F1 : {cv_f1.mean():.3f}  ± {cv_f1.std():.3f}")

# Simpan model klinis
joblib.dump({
    "model":        best_model_k,
    "model_name":   best_name_k,
    "features":     FEAT_100K,
    "feature_importance": fi_k,
    "type":         "klinis",
}, os.path.join(MODEL_DIR, "model_klinis.pkl"))
print(f"\n  ✅ Model klinis disimpan: models/model_klinis.pkl")


# ═══════════════════════════════════════════════════════════════
# ██  BAGIAN 2: MODEL GEJALA (UCI 529)
# ═══════════════════════════════════════════════════════════════
print("\n\n" + "█"*60)
print("  BAGIAN 2: MODEL GEJALA (UCI Early Stage Diabetes, 520 sampel)")
print("█"*60)

PATH_UCI = os.path.join(DATA_DIR, "diabetes_risk.csv")
print(f"\n[2a] Memuat {PATH_UCI}...")
dfuci = pd.read_csv(PATH_UCI)
dfuci.columns = (dfuci.columns.str.strip().str.lower()
                 .str.replace(" ", "_").str.replace(r"[^a-z0-9_]", "", regex=True))
target_uci = "class"

pos_vals = ["positive","yes","1","diabetic"]
dfuci["label"] = dfuci[target_uci].str.lower().str.strip().apply(
    lambda x: 1 if any(p in x for p in pos_vals) else 0)

FEAT_UCI = [c for c in dfuci.columns if c not in [target_uci, "label"]]

# Encode semua kolom kategorik → int menggunakan map (kompatibel pandas 2.x CoW)
encoded = {}
for col in FEAT_UCI:
    if dfuci[col].dtype == object:
        s = dfuci[col].str.strip().str.lower()
        if col == "gender":
            encoded[col] = s.map({"male": 1, "female": 0}).fillna(0).astype(int)
        else:
            encoded[col] = s.map({"yes": 1, "no": 0}).fillna(0).astype(int)
    else:
        encoded[col] = pd.to_numeric(dfuci[col], errors="coerce").fillna(0).astype(int)

# Rekonstruksi DataFrame bersih — hindari CoW dtype issue
dfuci = pd.concat(
    [pd.DataFrame(encoded), dfuci[[target_uci, "label"]].reset_index(drop=True)],
    axis=1
)

print(f"     Shape: {dfuci.shape} | Prevalensi: {dfuci['label'].mean()*100:.1f}%")
print(f"     Fitur: {FEAT_UCI}")

X_u = dfuci[FEAT_UCI].values.astype(float)
y_u = dfuci["label"].values
X_tr_u, X_te_u, y_tr_u, y_te_u = train_test_split(X_u, y_u, test_size=0.2,
                                                     random_state=42, stratify=y_u)

models_u = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                            learning_rate=0.08, random_state=42))
    ]),
}
if HAS_XGB:
    models_u["XGBoost"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                               use_label_encoder=False, eval_metric="logloss",
                               random_state=42, verbosity=0))
    ])

print(f"\n     {'Model':<22} {'Acc':>6} {'Sens':>6} {'Spec':>6} {'F1':>6} {'AUC':>6}")
print("     " + "-"*55)

results_u = {}; trained_u = {}
for name, model in models_u.items():
    print(f"     Melatih {name}...", end=" ", flush=True)
    model.fit(X_tr_u, y_tr_u)
    m = evaluate(name, model, X_te_u, y_te_u)
    results_u[name] = m; trained_u[name] = model
    print(f"Acc={m['Accuracy']:.3f} Sens={m['Sensitivity']:.3f} "
          f"Spec={m['Specificity']:.3f} F1={m['F1-Score']:.3f} AUC={m['ROC-AUC']:.3f}")

best_name_u  = max(results_u, key=lambda n: composite_score(results_u[n]))
best_model_u = trained_u[best_name_u]
print(f"\n  ✅ Model gejala terpilih: {best_name_u}")

clf_u = best_model_u.named_steps["clf"]
if hasattr(clf_u, "feature_importances_"):
    fi_u = dict(zip(FEAT_UCI, clf_u.feature_importances_.tolist()))
elif hasattr(clf_u, "coef_"):
    fi_u = dict(zip(FEAT_UCI, np.abs(clf_u.coef_[0]).tolist()))
else:
    fi_u = {f: 1/len(FEAT_UCI) for f in FEAT_UCI}

# Plot feature importance gejala
sorted_fi_u = sorted(fi_u.items(), key=lambda x: x[1], reverse=True)
plt.figure(figsize=(9, 6))
feats_u = [f for f,_ in sorted_fi_u]; vals_u = [v for _,v in sorted_fi_u]
colors_u = ["#EF5350" if v > np.mean(vals_u) else "#42A5F5" for v in vals_u]
plt.barh(feats_u[::-1], vals_u[::-1], color=colors_u[::-1])
plt.xlabel("Feature Importance")
plt.title(f"Feature Importance Gejala — {best_name_u}")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "fi_gejala.png"), dpi=100, bbox_inches="tight")
plt.close()

plot_results(best_model_u, X_te_u, y_te_u, best_name_u, "gejala")

cv_auc_u = cross_val_score(best_model_u, X_u, y_u, cv=5, scoring="roc_auc", n_jobs=-1)
print(f"\n     Cross-val AUC (5-fold): {cv_auc_u.mean():.3f} ± {cv_auc_u.std():.3f}")

joblib.dump({
    "model":        best_model_u,
    "model_name":   best_name_u,
    "features":     FEAT_UCI,
    "feature_importance": fi_u,
    "type":         "gejala",
}, os.path.join(MODEL_DIR, "model_gejala.pkl"))
print(f"  ✅ Model gejala disimpan: models/model_gejala.pkl")


# ═══════════════════════════════════════════════════════════════
# ██  SIMPAN METADATA GABUNGAN
# ═══════════════════════════════════════════════════════════════
print("\n\n" + "█"*60)
print("  MENYIMPAN METADATA GABUNGAN")
print("█"*60)

metadata = {
    "model_klinis": {
        "model_name":   best_name_k,
        "features":     FEAT_100K,
        "feature_importance": fi_k,
        "metrics":      results_k[best_name_k],
        "all_results":  results_k,
        "cv_auc_mean":  float(cv_auc.mean()),
        "cv_auc_std":   float(cv_auc.std()),
        "dataset": {
            "primary":   "diabetes_prediction_cleaned.csv (94K, Kaggle 2023 — cleaned)",
            "secondary": "diabetes_cleaned.csv (Pima Indians, UCI/NIDDK, Smith et al. 1988 — cleaned)",
            "n_total":   int(len(df_klinis)),
            "n_train":   int(len(X_tr_k)),
            "n_test":    int(len(X_te_k)),
        }
    },
    "model_gejala": {
        "model_name":   best_name_u,
        "features":     FEAT_UCI,
        "feature_importance": fi_u,
        "metrics":      results_u[best_name_u],
        "all_results":  results_u,
        "cv_auc_mean":  float(cv_auc_u.mean()),
        "cv_auc_std":   float(cv_auc_u.std()),
        "dataset": {
            "primary":   "UCI Early Stage Diabetes Risk Prediction (ID 529)",
            "reference": "Islam et al. (2020). DOI: 10.1007/978-981-13-8798-2_12",
            "n_total":   int(len(dfuci)),
            "n_train":   int(len(X_tr_u)),
            "n_test":    int(len(X_te_u)),
        }
    },
    "references": [
        "Islam, M.M.F., et al. (2020). Likelihood prediction of diabetes at early stage. "
        "Computer Vision and Machine Intelligence in Medical Image Analysis, pp.113-125. "
        "Springer. DOI: 10.1007/978-981-13-8798-2_12",
        "Smith, J.W., et al. (1988). Using the ADAP learning algorithm to forecast the onset "
        "of diabetes mellitus. Proc. Annual Symposium on Computer Application in Medical Care, pp.261-265.",
        "Uçar, M.G. (2023). Diabetes Prediction Dataset (100K). Kaggle. "
        "https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset",
        "American Diabetes Association. (2024). Standards of Care in Diabetes—2024. "
        "Diabetes Care, 47(Supplement 1). DOI: 10.2337/dc24-Sint",
        "International Diabetes Federation. (2023). IDF Diabetes Atlas, 11th ed. "
        "https://diabetesatlas.org",
    ]
}

with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("\n" + "█"*60)
print("  RINGKASAN HASIL")
print("█"*60)
print(f"\n  MODEL KLINIS ({best_name_k}) — {len(df_klinis):,} sampel:")
for k, v in results_k[best_name_k].items():
    print(f"    {k:>14}: {v:.4f}")
print(f"\n  MODEL GEJALA ({best_name_u}) — {len(dfuci)} sampel:")
for k, v in results_u[best_name_u].items():
    print(f"    {k:>14}: {v:.4f}")

print("\n" + "█"*60)
print("  🎉 PELATIHAN SELESAI! Jalankan: streamlit run app.py")
print("█"*60)
