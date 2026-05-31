# 🖼️ AI vs Real Image Classification

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success)

Proyek ini adalah model **Deep Learning** (CNN) yang dirancang untuk membedakan antara gambar anjing asli (*Real*) dan gambar anjing hasil generasi kecerdasan buatan (*AI*). Proyek ini dikembangkan sebagai bagian dari submission akhir Dicoding "Belajar Fundamental Deep Learning".

---

## 📊 Dataset & Preprocessing

<https://www.kaggle.com/datasets/albertobircoci/ai-generated-dogs-jpg-vs-real-dogs-jpg>

Dataset awal memiliki ketidakseimbangan (imbalance). Oleh karena itu, teknik **Manual Augmentation** diterapkan pada kelas minoritas untuk menyeimbangkan data sebelum masuk ke model.

- **Total Data Latih:** 23.000+ Gambar (Balanced)
- **Ukuran Input:** 150x150 pixel (RGB)
- **Teknik Augmentasi:**
  - Random Rotation
  - Flip (Horizontal/Vertical)
  - Brightness Adjustment
  - Shear & Warp Transformation

---

## 🧠 Arsitektur Model (CNN)

Model dibangun menggunakan arsitektur **Sequential** dengan detail sebagai berikut:

1.  **Feature Extraction Layer:**
    - 4 Blok Convolutional (Conv2D) + MaxPooling2D.
    - Filter bertingkat: 32 -> 64 -> 128 -> 256.
    - Aktivasi: `ReLU`.
2.  **Flatten Layer:** Mengubah fitur peta 2D menjadi vektor 1D.
3.  **Fully Connected Layer:**
    - Dense Layer (512 neuron).
    - Dropout (0.5): Mematikan 50% neuron secara acak untuk mencegah *Overfitting*.
4.  **Output Layer:**
    - 1 Neuron dengan aktivasi `Sigmoid` (Output 0 s.d 1).

---

## 📈 Hasil Evaluasi (Training Result)

Model dilatih menggunakan **Callback** (*EarlyStopping* & *ReduceLROnPlateau*) untuk mendapatkan hasil optimal.

| Metric | Nilai Akhir |
| :--- | :--- |
| **Akurasi Training** | **99.95%** |
| **Akurasi Validasi** | **96.56%** |
| **Loss Validasi** | **0.2165** |

> **Analisis:** Grafik plot menunjukkan kurva *Good Fitting*. Meskipun akurasi training mencapai 99.95%, model tetap mampu melakukan generalisasi dengan sangat baik pada data validasi (96.56%). Selisih akurasi yang kecil (~3.4%) dan Loss validasi yang stabil di angka 0.21 menandakan model tidak mengalami *Overfitting* yang signifikan.

---

## 🚀 Fitur & Deployment

Model ini telah diekspor ke berbagai format agar siap digunakan di berbagai platform:

1.  **SavedModel:** Format standar untuk deployment server.
2.  **TF-Lite:** Format ringan untuk aplikasi Android/iOS.
    - *Path:* `submission/model.tflite`
3.  **TFJS:** Format JSON untuk dijalankan di browser (Web).
    - *Path:* `submission/tfjs_model/`

---

## 🛠️ Cara Menggunakan

Untuk mencoba model ini menggunakan Python:

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# 1. Load Model
model = tf.keras.models.load_model('model_utama.h5')

# 2. Load Gambar
img = image.load_img('path/to/image.jpg', target_size=(150, 150))
x = image.img_to_array(img) / 255.0
x = np.expand_dims(x, axis=0)

# 3. Prediksi
prediction = model.predict(x)
if prediction < 0.5:
    print("Prediksi: AI Generated Image")
else:
    print("Prediksi: Real Image")
```
---

## 👤 Author

**Nama:** Daffa Naufal Akbar

[![Email](https://img.shields.io/badge/Email-daffa.naufal.akbar5%40gmail.com-red?logo=gmail&logoColor=white)](mailto:daffa.naufal.akbar5@gmail.com)
