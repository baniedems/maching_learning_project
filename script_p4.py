# ==== IMPORT LIBRARY ====
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==== 1. BACA DATASET ====
df = pd.read_csv(r"D:\tugas kuliah\Semester 5\ml\kelulusan_mahasiswa.csv")

# ==== 2. CEK MISSING VALUE ====
print("Missing value per kolom:")
print(df.isnull().sum())

# ==== 3. ISI MISSING VALUE (jika ada) ====
df['IPK'] = df['IPK'].fillna(df['IPK'].median())
df['Jumlah_Absensi'] = df['Jumlah_Absensi'].fillna(df['Jumlah_Absensi'].median())
df['Waktu_Belajar_Jam'] = df['Waktu_Belajar_Jam'].fillna(df['Waktu_Belajar_Jam'].median())
df['Lulus'] = df['Lulus'].fillna(df['Lulus'].mode()[0])

# ==== 4. HAPUS DUPLIKAT ====
df = df.drop_duplicates()

# ==== 5. CEK OUTLIER DENGAN BOXPLOT ====
for col in ['IPK', 'Jumlah_Absensi', 'Waktu_Belajar_Jam']:
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot {col}')
    plt.show()

# ==== 6. EXPLORATORY DATA ANALYSIS (EDA) ====
# Statistik deskriptif
print("\nStatistik Deskriptif:")
print(df.describe())

# Histogram distribusi IPK
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Distribusi IPK")
plt.show()

# Scatterplot IPK vs Waktu Belajar
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("IPK vs Waktu Belajar")
plt.show()

# Heatmap korelasi
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Heatmap Korelasi")
plt.show()

# ==== 7. FEATURE ENGINEERING ====
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

# Simpan dataset yang sudah diproses
df.to_csv("processed_kelulusan.csv", index=False)

print("\nDataset dengan fitur baru:")
print(df.head())

from sklearn.model_selection import train_test_split

X = df.drop('Lulus', axis=1)
y = df['Lulus']

# 70% Train, 30% sementara
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# 30% sementara jadi 15% val + 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print("Train:", X_train.shape, 
      "Validation:", X_val.shape, 
      "Test:", X_test.shape)


