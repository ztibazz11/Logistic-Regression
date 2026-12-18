import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# 1. Muat dataset sintetik
df = pd.read_csv("dataset_motor_konveyor.csv")

# Pilih hanya 3 fitur sensor saat pengamatan (kolom log tidak dipakai)
fitur = ["suhu_C", "arus_A", "getaran_rms_mms"]
X = df[fitur]
y = df["gagal_24jam"]

# 2. Pisahkan data latih dan data uji SEBELUM standardisasi (cegah kebocoran data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardisasi fitur hanya menggunakan parameter dari data latih
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Latih model Logistic Regression
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Hitung probabilitas kegagalan pada seluruh data uji
prob_test = model.predict_proba(X_test_scaled)[:, 1]

# 6. Demo 1 sampel uji (cari sampel yang probabilitasnya di antara 0.30 dan 0.50 agar kontras)
kandidat = np.where((prob_test >= 0.30) & (prob_test < 0.50))[0]
idx_sampel = kandidat[0] if len(kandidat) > 0 else 0

sampel_asli = X_test.iloc[idx_sampel]
sampel_prob = prob_test[idx_sampel]
label_asli = y_test.iloc[idx_sampel]

print("=== DEMO 1 SAMPEL UJI ===")
print(f"Data sensor  : Suhu = {sampel_asli['suhu_C']} °C, Arus = {sampel_asli['arus_A']} A, Getaran = {sampel_asli['getaran_rms_mms']} mm/s")
print(f"Label asli   : {label_asli} ({'Gagal' if label_asli == 1 else 'Aman'})")
print(f"Probabilitas : {sampel_prob:.4f} ({sampel_prob*100:.2f}%)")
print(f"Keputusan (Ambang 0.5): {int(sampel_prob >= 0.5)} ({'Gagal' if sampel_prob >= 0.5 else 'Aman'})")
print(f"Keputusan (Ambang 0.3): {int(sampel_prob >= 0.3)} ({'Gagal' if sampel_prob >= 0.3 else 'Aman'})")

# 7. Bandingkan dua ambang pada seluruh data uji (120 sampel)
print("\n=== PERBANDINGAN DUA AMBANG PADA DATA UJI ===")
for ambang in [0.5, 0.3]:
    y_pred = (prob_test >= ambang).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"\nAmbang = {ambang}")
    print(f"  - Kegagalan terdeteksi (True Positive)  : {tp}")
    print(f"  - Kegagalan terlewat   (False Negative) : {fn}")
    print(f"  - Alarm palsu          (False Positive) : {fp}")
    print(f"  - Aman tepat           (True Negative)  : {tn}")

# 8. Buat Visualisasi untuk Video & Slide
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Grafik 1: Cek Kewajaran Data (Arus vs Getaran)
aman = df[df["gagal_24jam"] == 0]
gagal = df[df["gagal_24jam"] == 1]
axes[0].scatter(aman["arus_A"], aman["getaran_rms_mms"], alpha=0.5, label="Aman (0)", color="#2b7bba")
axes[0].scatter(gagal["arus_A"], gagal["getaran_rms_mms"], alpha=0.7, label="Gagal 24 Jam (1)", color="#d9534f")
axes[0].set_title("Cek Kewajaran Data: Arus vs Getaran")
axes[0].set_xlabel("Arus Motor (A)")
axes[0].set_ylabel("Getaran RMS (mm/s)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# Grafik 2: Kurva Sigmoid & Posisi 1 Sampel Uji
z_range = np.linspace(-6, 6, 300)
sigmoid = 1 / (1 + np.exp(-z_range))
z_sampel = model.decision_function(X_test_scaled[idx_sampel].reshape(1, -1))[0]

axes[1].plot(z_range, sigmoid, color="#1f4e78", linewidth=2.5, label="Kurva Sigmoid")
axes[1].axhline(0.5, color="#e67e22", linestyle="--", label="Ambang 0.5")
axes[1].axhline(0.3, color="#27ae60", linestyle=":", linewidth=2, label="Ambang 0.3")
axes[1].scatter([z_sampel], [sampel_prob], color="#d9534f", s=90, zorder=5, label=f"Sampel Uji ({sampel_prob:.2f})")
axes[1].set_title("Fungsi Sigmoid & Ambang Keputusan")
axes[1].set_xlabel("Skor Linear (z)")
axes[1].set_ylabel("Probabilitas Gagal")
axes[1].legend(fontsize=8)
axes[1].grid(True, linestyle="--", alpha=0.4)

# Grafik 3: Perbandingan Kegagalan Terlewat vs Alarm Palsu
ambang_labels = ["Ambang 0.5", "Ambang 0.3"]
fn_counts = []
fp_counts = []
for ambang in [0.5, 0.3]:
    y_pred = (prob_test >= ambang).astype(int)
    _, fp, fn, _ = confusion_matrix(y_test, y_pred).ravel()
    fn_counts.append(fn)
    fp_counts.append(fp)

x_pos = np.arange(len(ambang_labels))
width = 0.35
axes[2].bar(x_pos - width/2, fn_counts, width, label="Kegagalan Terlewat (FN)", color="#d9534f")
axes[2].bar(x_pos + width/2, fp_counts, width, label="Alarm Palsu (FP)", color="#f0ad4e")
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(ambang_labels)
axes[2].set_title("Dampak Perubahan Ambang (Data Uji)")
axes[2].set_ylabel("Jumlah Sampel")
axes[2].legend(fontsize=8)
axes[2].grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("hasil_logistic_regression.png", dpi=150)
print("\nGrafik disimpan sebagai 'hasil_logistic_regression.png'")