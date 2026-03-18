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
    .resizeNearestNeighbor([150, 150]) // PENTING: Ubah 150x150 sesuai dengan ukuran input model saat Anda melatihnya (misal 150x150)
    .toFloat()
    .expandDims(); // Menambah dimensi batch menjadi [1, 150, 150, 3]

  // PENTING: Lakukan normalisasi jika saat training Anda melakukan rescale (misal dibagi 255)
  tensor = tensor.div(255.0);

  // Melakukan prediksi
  const predictions = await model.predict(tensor).data();

  // Mapping label (ganti sesuai label model Anda)
  const labels = ["Manuk A", "Manuk B", "Manuk C"]; // Edit sesuai label model
  const maxIdx = predictions.indexOf(Math.max(...predictions));
  const label = labels[maxIdx] || "Tidak diketahui";
  const prob = predictions[maxIdx].toFixed(4);
  resultDiv.innerText = `Prediksi: ${label} (${prob})`;
}
