# === Langkah 0 & 1: Load Data ===
import pandas as pd
from sklearn.model_selection import train_test_split

# Baca dataset hasil feature engineering
df = pd.read_csv("processed_kelulusan.csv")

# Pisahkan fitur (X) dan target (y)
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Split: Train 70%, Val 15%, Test 15%
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print("Ukuran data:", X_train.shape, X_val.shape, X_test.shape)


# === Langkah 2: Baseline Model Logistic Regression ===
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# Ambil kolom numerik
num_cols = X_train.select_dtypes(include="number").columns

# Preprocessing: imputasi + scaling
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols),
], remainder="drop")

# Logistic Regression baseline
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])

# Training di train set
pipe_lr.fit(X_train, y_train)

# Prediksi di validation set
y_val_pred = pipe_lr.predict(X_val)

# Evaluasi
print("\n=== Baseline Logistic Regression ===")
print("F1 Score (val):", f1_score(y_val, y_val_pred, average="macro"))
print("\nClassification Report (val):\n", classification_report(y_val, y_val_pred, digits=3))

# === Langkah 3: Model Alternatif Random Forest ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Definisi model Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

# Pipeline Random Forest (pakai preprocessing yang sama "pre")
pipe_rf = Pipeline([("pre", pre), ("clf", rf)])

# Training di train set
pipe_rf.fit(X_train, y_train)

# Prediksi di validation set
y_val_rf = pipe_rf.predict(X_val)

# Evaluasi Random Forest
print("\n=== Random Forest ===")
print("F1 Score (val):", f1_score(y_val, y_val_rf, average="macro"))
print("\nClassification Report (val):\n", classification_report(y_val, y_val_rf, digits=3))

# ==== SIMULASI DATASET LEBIH BESAR ====
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

# Buat dataset simulasi (50 baris)
np.random.seed(42)
df = pd.DataFrame({
    "IPK": np.random.uniform(2.0, 4.0, 50),
    "Jumlah_Absensi": np.random.randint(0, 15, 50),
    "Waktu_Belajar_Jam": np.random.randint(1, 12, 50),
})
df["Lulus"] = ((df["IPK"] > 3.0) & (df["Waktu_Belajar_Jam"] > 6)).astype(int)

X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# Preprocessing
num_cols = X_train.columns
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols),
])

# Logistic Regression
logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
pipe_lr = Pipeline([("pre", pre), ("clf", logreg)])
pipe_lr.fit(X_train, y_train)
y_val_pred = pipe_lr.predict(X_val)

print("=== Logistic Regression ===")
print("F1 Score (val):", f1_score(y_val, y_val_pred, average="macro"))
print(classification_report(y_val, y_val_pred))

# Random Forest
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)
pipe_rf = Pipeline([("pre", pre), ("clf", rf)])
pipe_rf.fit(X_train, y_train)
y_val_rf = pipe_rf.predict(X_val)

print("=== Random Forest ===")
print("F1 Score (val):", f1_score(y_val, y_val_rf, average="macro"))
print(classification_report(y_val, y_val_rf))

# === Langkah 4: Validasi Silang & Tuning Ringkas ===
from sklearn.model_selection import StratifiedKFold, GridSearchCV

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Parameter grid untuk tuning
param = {
    "clf__max_depth": [None, 12, 20, 30],
    "clf__min_samples_split": [2, 5, 10]
}

# GridSearch dengan pipeline Random Forest
gs = GridSearchCV(pipe_rf, param_grid=param, cv=skf,
                  scoring="f1_macro", n_jobs=-1, verbose=1)

gs.fit(X_train, y_train)

print("\n=== Hasil GridSearch ===")
print("Best params:", gs.best_params_)
print("Best CV F1:", gs.best_score_)

# Pakai model terbaik
best_rf = gs.best_estimator_
y_val_best = best_rf.predict(X_val)

print("\n=== Best Random Forest (val set) ===")
print("Best RF F1(val):", f1_score(y_val, y_val_best, average="macro"))
print(classification_report(y_val, y_val_best))

# === Langkah 5: Evaluasi Akhir di Test Set ===
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_curve, roc_curve
import matplotlib.pyplot as plt

final_model = best_rf  # atau pipe_lr jika baseline lebih baik
y_test_pred = final_model.predict(X_test)

print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC-AUC (jika ada predict_proba)
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:,1]
    try:
        print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
    except:
        pass
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(); plt.plot(fpr, tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (test)")
    plt.tight_layout(); plt.savefig("roc_test.png", dpi=120)

    # === Langkah 6 (Opsional): Simpan Model ===
import joblib
joblib.dump(final_model, "model.pkl")
print("Model tersimpan ke model.pkl")
 
