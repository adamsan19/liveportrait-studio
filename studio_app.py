#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LivePortrait Studio — Text→Video & Image→Video dengan LivePortrait (Gradio UI)

Dijalankan dari dalam folder repo LivePortrait:
    python studio_app.py --share

Fitur:
  * Tab "Text → Video"  : teks → potret (Pollinations/FLUX, gratis tanpa API key) → LivePortrait → video
  * Tab "Image → Video" : foto potret + (preset gerakan | video referensi upload) → LivePortrait → video
  * Opsi animasi: region (all/exp/pose/lip/eyes), kekuatan gerakan, stitching, paste-back, dll.
"""

import argparse
import datetime
import io
import os
import random
import shutil
import sys
import time
import traceback
import urllib.parse
import uuid

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import requests
import gradio as gr
from PIL import Image

from src.gradio_pipeline import GradioPipeline
from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig

# --------------------------------------------------------------------------- #
# Paths & konstanta
# --------------------------------------------------------------------------- #
OUT_DIR = os.path.join(ROOT, "studio_outputs")
WORK_DIR = os.path.join(ROOT, "animations")
ASSETS = os.path.join(ROOT, "assets", "examples")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)


def _now():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# Preset gerakan bawaan LivePortrait (template .pkl = ekspresi cepat; .mp4 = video contoh)
DRIVING_PRESETS = [
    ("💬 Ngobrol santai — template 'talking'", "assets/examples/driving/talking.pkl"),
    ("😄 Tertawa — template 'laugh'", "assets/examples/driving/laugh.pkl"),
    ("😊 Malu & senyum — template 'shy'", "assets/examples/driving/shy.pkl"),
    ("😉 Kedip genit — template 'wink'", "assets/examples/driving/wink.pkl"),
    ("😮 Buka mulut — template 'open_lip'", "assets/examples/driving/open_lip.pkl"),
    ("🙁 Sedih / merengut — template 'aggrieved'", "assets/examples/driving/aggrieved.pkl"),
    ("🙅 Geleng kepala — template 'shake_face'", "assets/examples/driving/shake_face.pkl"),
    ("🎥 Video contoh d0 (gerak alami)", "assets/examples/driving/d0.mp4"),
    ("🎥 Video contoh d18", "assets/examples/driving/d18.mp4"),
    ("🎥 Video contoh d19", "assets/examples/driving/d19.mp4"),
    ("🎥 Video contoh d14", "assets/examples/driving/d14.mp4"),
    ("🎥 Video contoh d6", "assets/examples/driving/d6.mp4"),
    ("🎥 Video contoh d20", "assets/examples/driving/d20.mp4"),
]
DRIVING_PRESETS = [(label, rel) for label, rel in DRIVING_PRESETS if os.path.exists(os.path.join(ROOT, rel))]
if not DRIVING_PRESETS:  # jaga-jaga bila struktur repo berubah
    DRIVING_PRESETS = [("🎥 Video contoh d0 (gerak alami)", "assets/examples/driving/d0.mp4")]
DEFAULT_PRESET = DRIVING_PRESETS[0][1]

STYLE_PRESETS = {
    "📷 Fotorealistis (studio)": "photorealistic portrait photograph, natural skin texture, soft studio lighting, sharp focus, 85mm lens, high detail",
    "🎬 Sinematik": "cinematic film still portrait, dramatic moody lighting, shallow depth of field, 35mm film grain, color graded",
    "🌸 Anime / ilustrasi": "anime style portrait illustration, clean line art, vibrant colors, detailed expressive eyes, studio quality",
    "🧸 3D kartun (Pixar-like)": "3D animated character portrait, Pixar style, soft global illumination, big expressive eyes, cute, high quality render",
    "💼 Profesional (headshot)": "professional corporate headshot, neutral clean background, business attire, soft key light, confident friendly smile",
    "🌆 Street / urban": "urban street portrait at dusk, neon lights bokeh background, candid natural look, cinematic photography",
}

RATIOS = {
    "1:1 — kotak (paling disarankan)": (1024, 1024),
    "3:4 — potret": (896, 1152),
    "9:16 — vertikal (Reels/TikTok)": (768, 1344),
    "4:3 — landscape": (1152, 864),
}

PROMPT_PREFIX = (
    "solo portrait, one single person only, close-up face and shoulders, "
    "head centered, face clearly visible and looking at the camera, "
)
PROMPT_SUFFIX = ", shoulders up frame, detailed face, no text, no watermark, no logo, no collage, no multiple people"

IMAGE_EXAMPLES = [
    [os.path.join(ASSETS, "source", n)]
    for n in ("s9.jpg", "s6.jpg", "s10.jpg", "s5.jpg", "s7.jpg", "s12.jpg", "s22.jpg", "s23.jpg")
    if os.path.exists(os.path.join(ASSETS, "source", n))
]
PROMPT_EXAMPLES = [
    ["wanita muda ramah tersenyum, rambut hitam panjang, kemeja putih polos"],
    ["pria dewasa berjenggot rapi, kacamata, jas biru, ekspresi percaya diri"],
    ["perempuan berhijab warna pastel, senyum hangat, latar taman bunga"],
    ["karakter kartun 3D ceria, rambut keriting, topi jerami, tersenyum lebar"],
    ["nenek tua bijak dengan kerutan ramah, syal rajut, cahaya jendela hangat"],
]

# --------------------------------------------------------------------------- #
# Pipeline LivePortrait
# --------------------------------------------------------------------------- #
def partial_fields(target_class, kwargs):
    return target_class(**{k: v for k, v in kwargs.items() if hasattr(target_class, k)})


def build_pipeline():
    args = ArgumentConfig()
    args.output_dir = WORK_DIR + os.sep
    args.flag_normalize_lip = False
    inference_cfg = partial_fields(InferenceConfig, args.__dict__)
    crop_cfg = partial_fields(CropConfig, args.__dict__)
    pipe = GradioPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg, args=args)
    return pipe


PIPE = None


def get_pipe():
    global PIPE
    if PIPE is None:
        print("[studio] Memuat model LivePortrait...")
        PIPE = build_pipeline()
        print("[studio] Model siap.")
    return PIPE


# --------------------------------------------------------------------------- #
# Text → Image (Pollinations, gratis, tanpa API key)
# --------------------------------------------------------------------------- #
def generate_image(prompt, style_label, ratio_label, seed):
    user_prompt = (prompt or "").strip()
    if not user_prompt:
        raise gr.Error("Tulis dulu deskripsi potret yang diinginkan, misalnya: 'wanita muda tersenyum, rambut hitam, kemeja putih'.")

    style = STYLE_PRESETS.get(style_label, STYLE_PRESETS["📷 Fotorealistis (studio)"])
    width, height = RATIOS.get(ratio_label, (1024, 1024))
    try:
        seed_int = int(seed)
    except Exception:
        seed_int = -1
    if seed_int is None or seed_int < 0:
        seed_int = random.randint(0, 2_147_483_647)

    full_prompt = f"{PROMPT_PREFIX}{user_prompt}, {style}{PROMPT_SUFFIX}"
    url = "https://image.pollinations.ai/prompt/" + urllib.parse.quote(full_prompt, safe="")

    last_err = "tidak diketahui"
    for model in ("flux", "turbo"):
        params = {
            "width": width,
            "height": height,
            "model": model,
            "nologo": "true",
            "enhance": "false",
            "seed": seed_int,
        }
        for attempt in range(2):
            try:
                r = requests.get(url, params=params, timeout=180)
                ctype = r.headers.get("content-type", "")
                if r.status_code == 200 and ctype.startswith("image") and len(r.content) > 2000:
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    safe_prompt = "".join(c if c.isalnum() else "_" for c in user_prompt)[:40].strip("_") or "portrait"
                    path = os.path.join(OUT_DIR, f"gen_{_now()}_{safe_prompt}_{uuid.uuid4().hex[:6]}.jpg")
                    img.save(path, format="JPEG", quality=95)
                    print(f"[studio] Gambar dibuat ({model}, seed={seed_int}) -> {path}")
                    return path
                last_err = f"HTTP {r.status_code} ({ctype or 'tanpa content-type'}): {r.text[:160]}"
            except Exception as e:  # jaringan / timeout
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 + attempt * 3)

    raise gr.Error(
        "Gagal membuat gambar dari teks (layanan teks-ke-gambar Pollinations sedang sibuk/limit). "
        f"Detail: {last_err}. Coba klik lagi, atau pakai tab 'Image → Video' dengan foto sendiri."
    )


# --------------------------------------------------------------------------- #
# Animasi (dipakai kedua tab)
# --------------------------------------------------------------------------- #
def animate(source_path, preset, driving_upload, region, drv_option, mult,
            stitching, pasteback, relative, norm_lip, crop_drv):
    if not source_path or not os.path.exists(source_path):
        raise gr.Error("Belum ada gambar potret. Upload foto di tab 'Image → Video' atau buat gambar dulu di tab 'Text → Video'.")

    if driving_upload:
        driving_path = driving_upload
        v_tab = "Video"
    else:
        driving_path = preset or DEFAULT_PRESET
        if not os.path.isabs(driving_path):
            driving_path = os.path.join(ROOT, driving_path)
        v_tab = "Pickle" if driving_path.lower().endswith(".pkl") else "Video"

    if not os.path.exists(driving_path):
        raise gr.Error(f"File gerakan tidak ditemukan: {driving_path}")

    kwargs = dict(
        input_source_image_path=source_path,
        input_driving_video_path=driving_path if v_tab == "Video" else None,
        input_driving_video_pickle_path=driving_path if v_tab == "Pickle" else None,
        flag_normalize_lip=bool(norm_lip),
        flag_relative_input=bool(relative),
        flag_do_crop_input=True,
        flag_remap_input=bool(pasteback),
        flag_stitching_input=bool(stitching),
        animation_region=region,
        driving_option_input=drv_option,
        driving_multiplier=float(mult),
        flag_crop_driving_video_input=bool(crop_drv),
        scale=2.3,
        vx_ratio=0.0,
        vy_ratio=-0.125,
        scale_crop_driving_video=2.2,
        vx_ratio_crop_driving_video=0.0,
        vy_ratio_crop_driving_video=-0.1,
        driving_smooth_observation_variance=3e-7,
        tab_selection="Image",
        v_tab_selection=v_tab,
    )

    try:
        res = get_pipe().execute_video(**kwargs)
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        msg = f"{type(e).__name__}: {e}"
        hint = ""
        low = msg.lower()
        if "face" in low or "crop" in low or "detect" in low:
            hint = " Pastikan foto berisi 1 wajah manusia yang jelas, menghadap kamera, tidak tertutup masker/kacamata hitam."
        elif "cuda" in low or "memory" in low:
            hint = " Coba turunkan durasi video referensi atau restart runtime (Runtime → Restart session)."
        raise gr.Error(f"Animasi gagal: {msg}.{hint}")

    out_main = res[0] if isinstance(res, (tuple, list)) else res
    if not out_main or not isinstance(out_main, str) or not os.path.exists(out_main):
        raise gr.Error("Animasi selesai tetapi file video hasil tidak ditemukan.")

    final_path = os.path.join(OUT_DIR, f"video_{_now()}_{uuid.uuid4().hex[:6]}.mp4")
    shutil.copy(out_main, final_path)
    print(f"[studio] Video selesai -> {final_path}")
    return final_path


# --------------------------------------------------------------------------- #
# Handler UI
# --------------------------------------------------------------------------- #
def ui_generate(prompt, style, ratio, seed):
    return generate_image(prompt, style, ratio, seed)


def ui_image_to_video(source_path, driving_upload, preset, region, drv_option, mult,
                      stitching, pasteback, relative, norm_lip, crop_drv):
    return animate(source_path, preset, driving_upload, region, drv_option, mult,
                   stitching, pasteback, relative, norm_lip, crop_drv)


def ui_text_to_video(gen_img, prompt, style, ratio, seed, preset, region, drv_option, mult,
                     stitching, pasteback, relative, norm_lip, crop_drv):
    if not gen_img or not os.path.exists(gen_img):
        gen_img = generate_image(prompt, style, ratio, seed)
    final_path = animate(gen_img, preset, None, region, drv_option, mult,
                         stitching, pasteback, relative, norm_lip, crop_drv)
    return gen_img, final_path


# --------------------------------------------------------------------------- #
# Tampilan Gradio
# --------------------------------------------------------------------------- #
CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
.lp-header {background: linear-gradient(120deg,#4f46e5 0%,#9333ea 55%,#ec4899 100%);
            color:#fff; border-radius:18px; padding:22px 26px; margin-bottom:6px;}
.lp-header h1 {margin:0 0 6px 0; font-size:1.65rem; font-weight:800; letter-spacing:.2px;}
.lp-header p {margin:0; opacity:.95; font-size:.98rem;}
.lp-foot {text-align:center; opacity:.65; font-size:.82rem; margin-top:8px;}
"""

HEADER_HTML = """
<div class="lp-header">
  <h1>🎭 LivePortrait Studio — Text&nbsp;→&nbsp;Video &amp; Image&nbsp;→&nbsp;Video</h1>
  <p>Ubah teks atau foto potret menjadi video wajah bergerak (senyum, ngobrol, tertawa, angguk) dengan LivePortrait di GPU Colab.</p>
</div>
"""

INFO_MD = """
### ℹ️ Panduan singkat & catatan penting

**Cara pakai**
1. **Tab 📝 Text → Video** — tulis deskripsi potret → pilih gaya & rasio → klik **Buat Gambar** (opsional, bisa juga langsung **Jadikan Video**). Lalu pilih **preset gerakan** dan klik **Jadikan Video**.
2. **Tab 🖼️ Image → Video** — upload foto potret (atau klik salah satu contoh) → pilih **preset gerakan** *atau* upload video referensi → klik **Animasikan jadi Video**.
3. Hasil muncul di panel kanan; klik ikon **unduh (↓)** di pojok video untuk menyimpan MP4.

**Yang perlu diketahui**
- LivePortrait menggerakkan **wajah & kepala** (ekspresi, mata, mulut, pose kepala). **Badan, tangan, dan latar belakang tidak bergerak**.
- **Text → Video** di sini = teks → gambar potret (layanan gratis *Pollinations/FLUX*, tanpa API key) → dianimasikan LivePortrait dengan template gerakan. Ini bukan generator video penuh seperti Sora/Veo.
- LivePortrait **tidak** melakukan sinkronisasi bibir dengan audio; gerakan mulut mengikuti template/video referensi.
- Gunakan foto dengan **satu wajah jelas, menghadap kamera**, pencahayaan cukup. Hindari wajah tertutup, terlalu miring, atau lebih dari satu orang.
- Template `.pkl` (talking, laugh, wink, …) cepat dan tanpa audio. Preset `.mp4` / video referensi upload akan membawa **audio** dari video referensi ke hasil.
- Jika hasil terlihat aneh di tepi wajah: coba matikan **paste-back** atau **stitching**, atau turunkan **kekuatan gerakan**.
- Link publik Gradio (`https://xxxx.gradio.live`) berlaku selama sesi Colab berjalan (maks. ±72 jam). Notebook ini sendiri bisa dibagikan lewat tautan GitHub-nya.
"""

FAQ_MD = """
**Troubleshooting kilat**
- *"CUDA out of memory"* → pakai video referensi lebih pendek, atau **Runtime → Restart session** lalu jalankan ulang sel dari awal.
- *Wajah tidak terdeteksi* → ganti foto (wajah lebih besar & jelas) atau ulangi generate dengan prompt yang menyebut "close-up portrait".
- *Gambar hasil teks aneh / ada 2 orang* → tambahkan "satu orang" di prompt, atau naikkan seed lain (ubah angka seed).
- *Link gradio.live tidak muncul* → tunggu 1–2 menit, atau restart sel terakhir (Stop lalu Run lagi).
"""


def build_demo():
    with gr.Blocks(title="LivePortrait Studio", theme=gr.themes.Soft(primary_hue="violet", secondary_hue="pink"), css=CSS) as demo:
        gr.HTML(HEADER_HTML)

        with gr.Tabs():
            # ------------------------------------------------------------------ #
            with gr.Tab("📝 Text → Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Deskripsi potret (teks)",
                            placeholder="contoh: wanita muda ramah tersenyum, rambut hitam panjang, kemeja putih polos",
                            lines=3,
                        )
                        with gr.Row():
                            style = gr.Dropdown(choices=list(STYLE_PRESETS.keys()), value=list(STYLE_PRESETS.keys())[0], label="Gaya gambar")
                            ratio = gr.Dropdown(choices=list(RATIOS.keys()), value=list(RATIOS.keys())[0], label="Rasio / ukuran")
                        with gr.Row():
                            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = acak)")
                            preset_t = gr.Dropdown(choices=DRIVING_PRESETS, value=DEFAULT_PRESET, label="Preset gerakan")
                        btn_gen = gr.Button("🎨 1. Buat Gambar dari Teks", variant="secondary")
                        btn_anim_t = gr.Button("🎬 2. Jadikan Video", variant="primary")
                        if PROMPT_EXAMPLES:
                            gr.Examples(examples=PROMPT_EXAMPLES, inputs=[prompt], label="Contoh prompt (klik untuk memakai)")
                    with gr.Column(scale=1):
                        gen_img = gr.Image(type="filepath", label="Potret hasil teks (bisa kamu ganti/upload manual)", height=430)
                        out_text = gr.Video(label="Hasil video (Text → Video)", height=430)
                gr.Markdown("💡 Tip: klik **Buat Gambar** dulu untuk melihat & memastikan potretnya bagus, baru klik **Jadikan Video**. Atau klik langsung **Jadikan Video** — gambar akan dibuat otomatis.")

            # ------------------------------------------------------------------ #
            with gr.Tab("🖼️ Image → Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        src_img = gr.Image(type="filepath", label="1) Foto potret (source)", height=380)
                        if IMAGE_EXAMPLES:
                            gr.Examples(examples=IMAGE_EXAMPLES, inputs=[src_img], label="Contoh potret (klik untuk memakai)")
                    with gr.Column(scale=1):
                        drv_video = gr.Video(label="2a) Upload video referensi — opsional (menimpa preset)")
                        preset_img = gr.Dropdown(choices=DRIVING_PRESETS, value=DEFAULT_PRESET, label="2b) atau pilih preset gerakan")
                        btn_anim_img = gr.Button("🎬 Animasikan jadi Video", variant="primary")
                        out_img = gr.Video(label="Hasil video (Image → Video)", height=380)

            # ------------------------------------------------------------------ #
            with gr.Tab("ℹ️ Panduan & Catatan"):
                gr.Markdown(INFO_MD)
                gr.Markdown(FAQ_MD)

        # Pengaturan animasi bersama untuk kedua tab
        with gr.Accordion("⚙️ Pengaturan animasi lanjutan (berlaku untuk kedua tab)", open=False):
            with gr.Row():
                region = gr.Radio(choices=["all", "exp", "pose", "lip", "eyes"], value="all", label="Region animasi (all = semua)")
                drv_option = gr.Radio(choices=["expression-friendly", "pose-friendly"], value="expression-friendly", label="Mode gerakan")
                mult = gr.Slider(minimum=0.0, maximum=2.0, step=0.05, value=1.0, label="Kekuatan gerakan (driving multiplier)")
            with gr.Row():
                stitch = gr.Checkbox(value=True, label="Stitching (jahit wajah ke gambar)")
                pasteback = gr.Checkbox(value=True, label="Paste-back (kembalikan ke gambar asli)")
                relative = gr.Checkbox(value=True, label="Gerakan relatif")
                norm_lip = gr.Checkbox(value=False, label="Normalisasi bibir")
                crop_drv = gr.Checkbox(value=False, label="Crop otomatis video referensi")

        gr.Markdown("Dibangun dari [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) (Kling AI) • Teks→gambar oleh Pollinations • Jalankan di Google Colab (GPU T4)", elem_classes=["lp-foot"])

        common = [region, drv_option, mult, stitch, pasteback, relative, norm_lip, crop_drv]

        btn_gen.click(fn=ui_generate, inputs=[prompt, style, ratio, seed], outputs=[gen_img])
        btn_anim_t.click(
            fn=ui_text_to_video,
            inputs=[gen_img, prompt, style, ratio, seed, preset_t] + common,
            outputs=[gen_img, out_text],
        )
        btn_anim_img.click(
            fn=ui_image_to_video,
            inputs=[src_img, drv_video, preset_img] + common,
            outputs=[out_img],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="LivePortrait Studio (Gradio)")
    parser.add_argument("--share", action="store_true", help="Buat link publik *.gradio.live")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-preload", action="store_true", help="Jangan memuat model saat start (dimuat saat pertama dipakai)")
    args = parser.parse_args()

    if not args.no_preload:
        try:
            get_pipe()
        except Exception as e:
            print(f"[studio] Peringatan: model gagal dimuat saat start: {e}")
            traceback.print_exc()

    demo = build_demo()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
