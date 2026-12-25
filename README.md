# 🎭 LivePortrait Studio — Text → Video & Image → Video (UI lengkap di Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamsan19/liveportrait-studio/blob/main/LivePortrait_Studio.ipynb)

**▶️ Buka langsung di Google Colab (gratis, GPU T4):**
**https://colab.research.google.com/github/adamsan19/liveportrait-studio/blob/main/LivePortrait_Studio.ipynb**

Notebook ini menjalankan **LivePortrait Studio** — antarmuka web (Gradio) dengan link publik `*.gradio.live` untuk mengubah teks atau foto menjadi video wajah bergerak memakai [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) (Kling AI).

## ✨ Fitur

| Mode | Input | Proses |
|---|---|---|
| 📝 **Text → Video** | teks deskripsi potret | teks → gambar potret (Pollinations/FLUX, gratis tanpa API key) → LivePortrait → MP4 |
| 🖼️ **Image → Video** | foto potret + preset gerakan / video referensi | LivePortrait → MP4 |

- **13 preset gerakan bawaan**: ngobrol (`talking`), tertawa (`laugh`), malu (`shy`), kedip (`wink`), buka mulut (`open_lip`), sedih (`aggrieved`), geleng kepala (`shake_face`), serta video contoh `d0` `d18` `d19` `d14` `d6` `d20`.
- **Upload video referensi sendiri** — gerakan ditiru dan audio referensi ikut terbawa ke hasil.
- **6 gaya gambar** (fotorealistis, sinematik, anime, 3D kartun, headshot profesional, street) dan **4 rasio** (1:1, 3:4, 9:16, 4:3) + seed.
- **Pengaturan lanjutan**: region animasi (`all/exp/pose/lip/eyes`), kekuatan gerakan (driving multiplier), stitching, paste-back, gerakan relatif, normalisasi bibir, crop otomatis video referensi.
- Tab **Panduan & Catatan** langsung di dalam UI, plus fitur unduh ZIP semua hasil.

## 🚀 Cara pakai (di Colab)

1. Buka tautan Colab di atas → login dengan akun Google.
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all** (atau jalankan Langkah 1 → 2 → 3 → 4 berurutan, ±5–8 menit).
4. Di sel **Langkah 4**, klik link publik yang muncul: `Running on public URL: https://xxxxxxxx.gradio.live`.
5. Di UI: pilih tab **Text → Video** atau **Image → Video**, buat video, lalu unduh MP4-nya.

> ℹ️ Link `*.gradio.live` bersifat publik dan aktif selama sel Langkah 4 berjalan (maks. ±72 jam per sesi Colab). Notebook-nya sendiri bisa dibagikan permanen lewat tautan GitHub ini.

## 📁 Isi repo

| File | Keterangan |
|---|---|
| `LivePortrait_Studio.ipynb` | Notebook Colab siap jalan (4 langkah + unduh ZIP hasil) |
| `studio_app.py` | Kode aplikasi Gradio UI (ditulis otomatis ke `/content/LivePortrait/studio_app.py` oleh Langkah 3) |

## ⚠️ Batasan penting

- LivePortrait menganimasikan **wajah & kepala** (ekspresi, mata, mulut, pose kepala). **Badan, tangan, dan latar belakang tidak bergerak.**
- **Text → Video** = teks → gambar potret → animasi LivePortrait dengan template gerakan. Ini **bukan** generator video penuh seperti Sora/Veo.
- LivePortrait **tidak** melakukan sinkronisasi bibir dengan audio; gerakan mulut mengikuti template/video referensi.
- Gunakan foto dengan **satu wajah jelas menghadap kamera**. Hindari wajah tertutup, terlalu miring, atau lebih dari satu orang.
- Layanan teks → gambar memakai Pollinations (gratis, tanpa API key) — sesekali bisa sibuk/limit; klik ulang atau gunakan foto sendiri.

## 🧰 Troubleshooting

- **Langkah 1 terasa lama/"stuck"** → normal 3–8 menit (mengunduh ±600 MB paket, termasuk `onnxruntime-gpu` ±280 MB). Notebook **v2** menampilkan progres instal. Jika Colab memakai **Python 3.13**, notebook otomatis menyiapkan environment Python 3.12 via `uv` (karena pin LivePortrait tidak punya wheel untuk Python 3.13).
- `CUDA out of memory` → pakai video referensi lebih pendek, atau **Runtime → Restart session** lalu jalankan ulang dari Langkah 1.
- `Wajah tidak terdeteksi` → ganti foto dengan wajah lebih besar & jelas, atau ulangi generate dengan prompt "close-up portrait".
- Link `gradio.live` tidak muncul → tunggu 1–2 menit, atau Stop lalu Run ulang sel Langkah 4.
- Tepi wajah terlihat aneh → matikan **paste-back** / **stitching**, atau turunkan **kekuatan gerakan** di bagian "Pengaturan animasi lanjutan".

## 🙏 Kredit

- [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) — Kling AI Research (lihat lisensi di repo aslinya)
- [Gradio](https://www.gradio.app) — antarmuka web & link publik
- [Pollinations](https://pollinations.ai) — teks → gambar gratis
