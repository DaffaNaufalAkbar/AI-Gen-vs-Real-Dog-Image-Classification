async function loadModel() {
  try {
    // Path ini mengarah ke folder 'model' yang Anda buat
    model = await tf.loadLayersModel("./tfjs_model/model.json");
    document.getElementById("status").innerText =
      "Status: Model siap! Silakan upload gambar.";
    document.getElementById("imageUpload").disabled = false; // Aktifkan tombol upload
  } catch (error) {
    document.getElementById("status").innerText = "Error: Gagal memuat model.";
    console.error(error);
  }
}

// Panggil fungsi muat model saat web dibuka
loadModel();

// 2. Mengambil elemen HTML
const imageUpload = document.getElementById("imageUpload");
const imagePreview = document.getElementById("imagePreview");
const resultDiv = document.getElementById("result");

// 3. Logika saat pengguna mengupload gambar
imageUpload.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (file) {
    const reader = new FileReader();
    reader.onload = (event) => {
      imagePreview.src = event.target.result;
      imagePreview.style.display = "inline-block";

      // Setelah gambar selesai dimuat di layar, jalankan prediksi
      imagePreview.onload = () => predict(imagePreview);
    };
    reader.readAsDataURL(file);
  }
});

// 4. Fungsi Prediksi
async function predict(imgElement) {
  resultDiv.innerText = "Sedang memproses gambar...";

  // Mengubah gambar HTML menjadi Tensor
  let tensor = tf.browser
    .fromPixels(imgElement)
    .resizeNearestNeighbor([150, 150]) // Sesuai dengan ukuran input saat training
    .toFloat()
    .expandDims(); // Menambah dimensi batch menjadi [1, 150, 150, 3]

  // Normalisasi gambar dibagi 255.0
  tensor = tensor.div(255.0);

  // Melakukan prediksi
  const predictions = await model.predict(tensor).data();

  // PERBAIKAN LOGIKA KLASIFIKASI BINER & LABEL
  const prob = predictions[0]; // Karena biner, ambil nilai probabilitas pertama (indeks 0)
  let label = "";

  // Mapping mengikuti model IPYNB Anda
  if (prob > 0.5) {
      label = "AI Generated Image";
  } else {
      label = "Real Image";
  }

  // Tampilkan hasil probabilitasnya
  resultDiv.innerText = `Prediksi: ${label} (${prob.toFixed(4)})`;
}
