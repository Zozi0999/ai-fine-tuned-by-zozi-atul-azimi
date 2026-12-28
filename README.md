# AI Fine-Tuned by Zozi Atul Azimi

> Koleksi model AI hasil *fine-tuning*, *vocabulary pruning*, dan kuantisasi **ONNX INT8 / Edge-Ready** karya **Zozi Atul Azimi** (`Zozi0999`) — dirancang agar berjalan **100% offline, cepat, privat, dan hemat memori** di CPU desktop, server lokal, maupun Android.

![Models](https://img.shields.io/badge/Models-19%20Release%20Packages-1a73e8?style=flat-square) ![Total Size](https://img.shields.io/badge/Total%20Weights-4.79%20GB%20(Release%20v1.0.0)-0f9d58?style=flat-square) ![Runtime](https://img.shields.io/badge/Runtime-ONNX%20%7C%20Piper%20%7C%20Sherpa--ONNX%20%7C%20Android-ea4335?style=flat-square) ![Languages](https://img.shields.io/badge/Languages-Indonesian%20%26%20English-fbbc04?style=flat-square)

**Unduh Semua Bobot Model (ZIP):** Semua arsip bobot model di-hosting secara resmi dan gratis di [**GitHub Releases `v1.0.0`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/tag/v1.0.0) sehingga repositori Git ini tetap super ringan (berisi dokumentasi lengkap, `configs/` JSON asli setiap model, kode sumber Android `android/ZozResonantBrain.kt`, `models_catalog.json`, dan verifikasi integritas `SHA256SUMS.txt`).

## Daftar Isi

- [Arsitektur Ekosistem AI Offline ZOZ](#arsitektur-ekosistem-ai-offline-zoz)
- [Ringkasan Seluruh Model & Link Unduh](#ringkasan-seluruh-model--link-unduh)
- [Panduan Cepat Memilih Kepribadian & Nada Suara TTS](#panduan-cepat-memilih-kepribadian--nada-suara-tts)
- [Penjelasan Detail: Kepribadian, Nada & Kegunaan Setiap Model](#penjelasan-detail-kepribadian-nada--kegunaan-setiap-model)
  - [1. Neural TTS — Suara Bahasa Indonesia (7 Model)](#1-neural-tts--suara-bahasa-indonesia-7-model)
  - [2. Neural TTS — Suara Bahasa Inggris AS (3 Model)](#2-neural-tts--suara-bahasa-inggris-as-3-model)
  - [3. TTS Text Normalizer — Pra-Pemroses Naskah (1 Model)](#3-tts-text-normalizer--pra-pemroses-naskah-1-model)
  - [4. Speech-to-Text — Whisper Pro ID–EN & Android Resonant Brain (4 Paket)](#4-speech-to-text--whisper-pro-iden--android-resonant-brain-4-paket)
  - [5. Neural Machine Translation — NLLB-200 ID ↔ EN (2 Model)](#5-neural-machine-translation--nllb-200-id--en-2-model)
  - [6. Vision-Language Model — Screen VLM Agent (1 Model)](#6-vision-language-model--screen-vlm-agent-1-model)
  - [7. Multilingual Semantic Embedding — E5-Small ID–EN (1 Model)](#7-multilingual-semantic-embedding--e5-small-iden-1-model)
- [Cara Menjalankan & Mengintegrasikan Model](#cara-menjalankan--mengintegrasikan-model)
- [Verifikasi Integritas File (SHA-256)](#verifikasi-integritas-file-sha-256)
- [Struktur Repositori & Lisensi Upstream](#struktur-repositori--lisensi-upstream)

## Arsitektur Ekosistem AI Offline ZOZ

Keenam keluarga model dalam repositori ini saling melengkapi membentuk tumpukan (*stack*) AI multimodal 100% lokal:

```mermaid
flowchart LR
    Audio["Audio Pengguna (16 kHz)"] --> STT["Whisper Pro v1/v2 INT8 + ZozResonantBrain"]
    Screen["Tangkapan Layar UI"] --> VLM["ZOZ Screen VLM INT8 (Vision + Tool-Call)"]
    STT -->|"Transkrip ID/EN"| Brain["Logika Aplikasi / RAG"]
    VLM -->|"Aksi & Deskripsi UI"| Brain
    Brain <-->|"Vektor 384-dim"| Emb["ZOZ E5-Small ID-EN INT8"]
    Brain <-->|"Terjemahan ID <-> EN"| NLLB["NLLB-200 Optimal / Pruned INT8"]
    Brain -->|"Teks Mentah (Angka/Simbol)"| Norm["ZOZ TTS Normalizer mT5 INT8"]
    Norm -->|"Teks Lisan Natural"| TTS["10 Model Suara Piper TTS (22.05 kHz)"]
    TTS --> Speaker["Output Audio Natural"]
```

## Ringkasan Seluruh Model & Link Unduh

Total **19 arsip unik** (~**4.79 GB**) tersedia di Release `v1.0.0`:

| # | Model | Kategori | Bahasa | Karakter / Nada Singkat | Ukuran ZIP | Unduh |
|---:|---|---|---|---|---:|---|
| 1 | [**ZOZ Andre ID (Male Neural TTS)**](#tts_andre_id_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Pria tegas, tenang, berwibawa | 55.70 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/tts_andre_id_by_zozi_atul_azimi.zip) |
| 2 | [**ZOZ Abigail ID v1 (Female Conversational TTS)**](#abigail_id_v1_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Wanita hangat, ramah, komunikatif | 55.71 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/abigail_id_v1_tts_by_zozi_atul_azimi.zip) |
| 3 | [**ZOZ Abigail ID v3 (Refined Storytelling TTS)**](#abigail_id_v3_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Wanita dewasa, lembut, stabil (audiobook) | 55.71 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/abigail_id_v3_tts_by_zozi_atul_azimi.zip) |
| 4 | [**ZOZ Dea ID (Calm & Ultra-Clear Female TTS)**](#dea_id_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Wanita kalem, sopan, paling jernih | 55.70 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/dea_id_tts_by_zozi_atul_azimi.zip) |
| 5 | [**ZOZ Imut ID Bundle (Sherpa-ONNX Ready Playful TTS)**](#imut_id_bundle_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Ceria & imut (siap Sherpa-ONNX) | 55.71 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/imut_id_bundle_tts_by_zozi_atul_azimi.zip) |
| 6 | [**ZOZ Super Imut ID v1 (Expressive Cute Anime-Style TTS)**](#super_imut_id_v1_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Super ceria, anime/companion v1 | 55.70 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_id_v1_tts_by_zozi_atul_azimi.zip) |
| 7 | [**ZOZ Super Imut ID v2 (Upgraded Cute Indonesian TTS)**](#super_imut_id_v2_tts_by_zozi_atul_azimi) | Neural TTS (Bahasa Indonesia) | `id-ID` | Super ceria & lebih halus (rekomendasi) | 55.71 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_id_v2_tts_by_zozi_atul_azimi.zip) |
| 8 | [**ZOZ Stanford EN (Academic US English TTS)**](#stanford_en_tts_by_zozi_atul_azimi) | Neural TTS (English US) | `en-US` | Akademik AS, intelektual, artikulatif | 55.65 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/stanford_en_tts_by_zozi_atul_azimi.zip) |
| 9 | [**ZOZ Super Imut EN (Model v1.0 — Cute English TTS)**](#super_imut_en_v1_tts_by_zozi_atul_azimi) | Neural TTS (English US) | `en-US` | Imut & ceria EN (Piper v1.0) | 55.72 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_en_v1_tts_by_zozi_atul_azimi.zip) |
| 10 | [**ZOZ Super Imut EN (Piper v1.5 — Modern Packaged Cute TTS)**](#super_imut_en_piper15_tts_by_zozi_atul_azimi) | Neural TTS (English US) | `en-US` | Imut & ceria EN (Piper v1.5 modern) | 55.72 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_en_piper15_tts_by_zozi_atul_azimi.zip) |
| 11 | [**ZOZ TTS Normalizer INT8 (Seq2Seq Text-to-Spoken Preprocessor)**](#tts_normalizer_int8_by_zozi_atul_azimi) | TTS Text Normalizer (NLP Seq2Seq) | `id-ID, en-US` | Teliti, ubah angka/simbol -> kata lisan | 328.06 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/tts_normalizer_int8_by_zozi_atul_azimi.zip) |
| 12 | [**ZOZ Whisper Pro v1 ID–EN INT8 (Indonesian-First Offline STT)**](#whisper_pro_v1_id_en_int8_by_zozi_atul_azimi) | Speech-to-Text (Whisper Pro ONNX INT8) | `id-ID, en-US` | Fokus akurat Bahasa Indonesia default | 267.96 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi.zip) |
| 13 | [**ZOZ Whisper Pro v2 ID–EN INT8 (Auto-Detect Bilingual STT)**](#whisper_pro_v2_id_en_int8_by_zozi_atul_azimi) | Speech-to-Text (Whisper Pro ONNX INT8) | `id-ID, en-US, multilingual` | Bilingual auto-detect ID–EN adaptif | 267.63 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi.zip) |
| 14 | [**ZOZ Whisper Pro v2 + Resonant Brain Android (Full Bundle)**](#whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi) | Speech-to-Text (Android Adaptive Edge AI) | `id-ID, en-US` | STT Android + belajar otomatis (14.5k fragmen) | 275.21 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi.zip) |
| 15 | [**ZOZ Resonant Brain v2 Compact Add-On (Android Lightweight)**](#whisper_pro_v2_resonant_brain_addon_by_zozi_atul_azimi) | Speech-to-Text (Android Adaptive Edge AI) | `id-ID, en-US` | Add-on memori adaptif Android hemat RAM | 6.10 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_resonant_brain_addon_by_zozi_atul_azimi.zip) |
| 16 | [**ZOZ NLLB-200 Optimal ID ↔ EN INT8 (Full-Vocab Translator)**](#nllb_optimal_id_en_int8_by_zozi_atul_azimi) | Neural Machine Translation (NLLB-200 INT8) | `id-ID, en-US, 200+ NLLB tokens` | Terjemahan kualitas maksimal (256k vocab) | 1.47 GB (1,508.94 MB) | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/nllb_optimal_id_en_int8_by_zozi_atul_azimi.zip) |
| 17 | [**ZOZ NLLB-200 Pruned ID ↔ EN INT8 (Fast Lightweight Translator)**](#nllb_pruned_id_en_int8_by_zozi_atul_azimi) | Neural Machine Translation (NLLB-200 INT8) | `id-ID, en-US` | Terjemahan cepat & 31% lebih ringan | 1.01 GB (1,035.88 MB) | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/nllb_pruned_id_en_int8_by_zozi_atul_azimi.zip) |
| 18 | [**ZOZ Screen VLM INT8 (Offline GUI Vision & Agentic Tool-Calling Model)**](#screen_vlm_int8_by_zozi_atul_azimi) | Vision-Language Model (Multimodal GUI Agent) | `id-ID, en-US` | Analitis, baca UI & JSON `<tool_call>` | 574.03 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/screen_vlm_int8_by_zozi_atul_azimi.zip) |
| 19 | [**ZOZ E5-Small ID–EN INT8 (Fast Multilingual Semantic Embedder)**](#e5_small_id_en_int8_by_zozi_atul_azimi) | Semantic Embedding & Retrieval (ONNX INT8) | `id-ID, en-US, multilingual` | Pemeta makna 384-dim super cepat (RAG) | 86.18 MB | [Download ZIP](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/e5_small_id_en_int8_by_zozi_atul_azimi.zip) |

## Panduan Cepat Memilih Kepribadian & Nada Suara TTS

Parameter prosodi VITS (`noise_scale`, `length_scale`, `noise_w`) secara langsung membentuk kestabilan dan tempo suara setiap persona:

| Persona Suara | Gender / Gaya | Bahasa | `noise_scale` | `length_scale` | `noise_w` | Paling Cocok Untuk |
|---|---|---|---:|---:|---:|---|
| Andre (`tts_andre_id_by_zozi_atul_azimi.zip`) | Pria Dewasa | `ID` | `0.667` | `1.00` | `0.80` | Berita, tutorial teknis, asisten pria |
| Abigail v1 (`abigail_id_v1_tts_by_zozi_atul_azimi.zip`) | Wanita Ramah | `ID` | `0.667` | `1.00` | `0.80` | Chatbot interaktif, IVR, asisten harian |
| Abigail v3 (`abigail_id_v3_tts_by_zozi_atul_azimi.zip`) | Wanita Elegan | `ID` | `0.500` | `1.02` | `0.75` | Audiobook, podcast, narasi panjang |
| Dea (`dea_id_tts_by_zozi_atul_azimi.zip`) | Wanita Kalem | `ID` | `0.400` | `1.03` | `0.75` | Edukasi, screen reader, bacaan santai & jernih |
| Imut Bundle (`imut_id_bundle_tts_by_zozi_atul_azimi.zip`) | Ceria Mobile | `ID` | `0.667` | `1.00` | `0.80` | Android/iOS Sherpa-ONNX (ada `tokens.txt`) |
| Super Imut ID v1 (`super_imut_id_v1_tts_by_zozi_atul_azimi.zip`) | Super Ceria | `ID` | `0.667` | `1.00` | `0.80` | VTuber, konten pendek, companion klasik |
| Super Imut ID v2 (`super_imut_id_v2_tts_by_zozi_atul_azimi.zip`) | Super Ceria v2 | `ID` | `0.667` | `1.00` | `0.80` | Rekomendasi utama AI companion imut ID |
| Stanford EN (`stanford_en_tts_by_zozi_atul_azimi.zip`) | Akademik AS | `EN-US` | `0.420` | `1.02` | `0.75` | Paper ilmiah, kuliah, presentasi teknis EN |
| Super Imut EN v1.0 (`super_imut_en_v1_tts_by_zozi_atul_azimi.zip`) | Super Ceria | `EN-US` | `0.667` | `1.00` | `0.80` | Runtime Piper 1.0, karakter imut EN |
| Super Imut EN v1.5 (`super_imut_en_piper15_tts_by_zozi_atul_azimi.zip`) | Super Ceria v1.5 | `EN-US` | `0.667` | `1.00` | `0.80` | Rekomendasi utama suara imut EN modern |

> **Tips Prosodi:** Semakin rendah `noise_scale` (mis. `0.40` pada **Dea** dan `0.42` pada **Stanford EN**), semakin tenang, bersih, dan konsisten intonasinya. `length_scale > 1.0` memperlambat tempo bicara sedikit agar artikulasi lebih nyaman didengar pada teks panjang.

## Penjelasan Detail: Kepribadian, Nada & Kegunaan Setiap Model

### 1. Neural TTS — Suara Bahasa Indonesia (7 Model)

<a id="tts_andre_id_by_zozi_atul_azimi"></a>
#### ZOZ Andre ID (Male Neural TTS)

- **Kepribadian (*Personality*):** Tegas, tenang, dewasa, berwibawa, dan terpercaya—layaknya presenter berita profesional, mentor teknologi, atau asisten virtual pria yang sigap dan tidak berlebihan.
- **Nada & Gaya Output (*Tone & Prosody*):** Maskulin-informatif, artikulasi jelas, ritme seimbang (`length_scale: 1.0`), ekspresivitas natural (`noise_scale: 0.667`, `noise_w: 0.8`) tanpa terdengar kaku atau monoton.
- **Kegunaan Utama (*Use Cases*):**
  - Voice assistant berbahasa Indonesia berkarakter pria dewasa
  - Narasi berita, ringkasan dokumen, dan pembacaan artikel teknis
  - Suara sistem notifikasi, navigasi, dan perangkat IoT/offline edge
  - Voice-over video edukasi, tutorial pemrograman, dan presentasi bisnis
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.5.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id)`, `piper_version: 1.5.0`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `hop_length: 256`, `onnx_file: model.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`model.onnx.json`](./configs/tts_andre_id_by_zozi_atul_azimi/model.onnx.json)
- **Unduh Bobot Model:** [**`tts_andre_id_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/tts_andre_id_by_zozi_atul_azimi.zip) (55.70 MB, SHA-256: `4c97379b43614336...`)

<a id="abigail_id_v1_tts_by_zozi_atul_azimi"></a>
#### ZOZ Abigail ID v1 (Female Conversational TTS)

- **Kepribadian (*Personality*):** Hangat, ramah, bersahabat, dan komunikatif—seperti rekan kerja atau customer service yang menyambut dengan senyum dan membuat lawan bicara merasa nyaman.
- **Nada & Gaya Output (*Tone & Prosody*):** Wanita natural & ekspresif, intonasi hidup dan dinamis (`noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`), sangat cocok untuk percakapan dua arah sehari-hari.
- **Kegunaan Utama (*Use Cases*):**
  - Chatbot suara interaktif dan asisten harian pribadi
  - Layanan pelanggan otomatis (IVR) dan resepsionis AI
  - Dialog interaktif aplikasi mobile, web, dan e-learning
  - Pembaca pesan notifikasi dan pengingat jadwal
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id_ID)`, `piper_version: 1.3.0`, `dataset: zoz_abigail_id`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `onnx_file: zoz_abigail_id.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_abigail_id.onnx.json`](./configs/abigail_id_v1_tts_by_zozi_atul_azimi/zoz_abigail_id.onnx.json)
- **Unduh Bobot Model:** [**`abigail_id_v1_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/abigail_id_v1_tts_by_zozi_atul_azimi.zip) (55.71 MB, SHA-256: `cb8fcdb0f2a18ee5...`)

<a id="abigail_id_v3_tts_by_zozi_atul_azimi"></a>
#### ZOZ Abigail ID v3 (Refined Storytelling TTS)

- **Kepribadian (*Personality*):** Lebih matang, lembut, elegan, dan menenangkan dibandingkan v1—seperti narator audiobook profesional yang sabar, halus, dan menjaga ketenangan pendengar.
- **Nada & Gaya Output (*Tone & Prosody*):** Halus, bersih, dan sangat stabil (`noise_scale: 0.5` yang lebih rendah mengurangi artefak acak), dengan tempo sedikit diperlambat (`length_scale: 1.02`) dan variasi durasi terkontrol (`noise_w: 0.75`).
- **Kegunaan Utama (*Use Cases*):**
  - Narasi audiobook, cerpen, dan podcast berbahasa Indonesia
  - Pembacaan materi pembelajaran dan artikel panjang tanpa melelahkan telinga
  - Voice-over profil perusahaan, dokumenter ringan, dan presentasi elegan
  - Asisten AI bergaya tenang untuk aplikasi produktivitas & kesehatan mental
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id_ID)`, `piper_version: 1.3.0`, `dataset: zoz_abigail_id_v3`, `noise_scale: 0.5`, `length_scale: 1.02`, `noise_w: 0.75`, `onnx_file: zoz_abigail_id.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_abigail_id.onnx.json`](./configs/abigail_id_v3_tts_by_zozi_atul_azimi/zoz_abigail_id.onnx.json)
- **Unduh Bobot Model:** [**`abigail_id_v3_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/abigail_id_v3_tts_by_zozi_atul_azimi.zip) (55.71 MB, SHA-256: `0f7ff2d5cd392ec8...`)

<a id="dea_id_tts_by_zozi_atul_azimi"></a>
#### ZOZ Dea ID (Calm & Ultra-Clear Female TTS)

- **Kepribadian (*Personality*):** Kalem, sopan, sabar, dan penuh empati—seperti tutor privat atau pemandu meditasi/edukasi yang menjelaskan langkah demi langkah dengan sangat tenang.
- **Nada & Gaya Output (*Tone & Prosody*):** Sangat lembut, bersih, dan paling terkontrol di seluruh lini TTS Indonesia (`noise_scale: 0.4`, paling rendah), tempo santai dan jelas (`length_scale: 1.03`, `noise_w: 0.75`) sehingga setiap suku kata terdengar jernih.
- **Kegunaan Utama (*Use Cases*):**
  - Pembacaan buku teks, modul belajar, dan penjelasan konseptual
  - Aksesibilitas (screen reader) bagi pengguna yang membutuhkan artikulasi lambat & jelas
  - Pemandu suara formal, pengumuman publik, dan instruksi langkah demi langkah
  - Narasi konten relaksasi, pengantar tidur, atau pendamping fokus belajar
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id_ID)`, `piper_version: 1.3.0`, `dataset: zoz_dea_id`, `noise_scale: 0.4`, `length_scale: 1.03`, `noise_w: 0.75`, `onnx_file: zoz_dea_id.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_dea_id.onnx.json`](./configs/dea_id_tts_by_zozi_atul_azimi/zoz_dea_id.onnx.json)
- **Unduh Bobot Model:** [**`dea_id_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/dea_id_tts_by_zozi_atul_azimi.zip) (55.70 MB, SHA-256: `6acb4e416ef9d889...`)

<a id="imut_id_bundle_tts_by_zozi_atul_azimi"></a>
#### ZOZ Imut ID Bundle (Sherpa-ONNX Ready Playful TTS)

- **Kepribadian (*Personality*):** Ceria, menggemaskan, ringan, dan bersahabat—seperti teman sebaya yang antusias dan menyenangkan, siap langsung ditanam di aplikasi mobile Android/iOS.
- **Nada & Gaya Output (*Tone & Prosody*):** Imut, cerah, dan lincah dengan gaya penyampaian bersih bergaya pembacaan modern (`dataset: news_tts`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`), dilengkapi `tokens.txt` untuk integrasi Sherpa-ONNX instan.
- **Kegunaan Utama (*Use Cases*):**
  - Integrasi TTS offline langsung di Android/iOS menggunakan Sherpa-ONNX (sudah termasuk `tokens.txt`)
  - Karakter maskot aplikasi, game indie, dan asisten AI ramah anak/remaja
  - Notifikasi suara interaktif yang ceria dan tidak membosankan
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX + Sherpa-ONNX Tokens (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id) + tokens.txt (161 tokens)`, `piper_version: 1.3.0`, `dataset: news_tts`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `onnx_file: zoz_imut_id.onnx (60.57 MB) + tokens.txt`
- **File Konfigurasi / Kode di Repo:** [`tokens.txt`](./configs/imut_id_bundle_tts_by_zozi_atul_azimi/tokens.txt), [`zoz_imut_id.onnx.json`](./configs/imut_id_bundle_tts_by_zozi_atul_azimi/zoz_imut_id.onnx.json)
- **Unduh Bobot Model:** [**`imut_id_bundle_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/imut_id_bundle_tts_by_zozi_atul_azimi.zip) (55.71 MB, SHA-256: `13f3db61978aadc2...`)

<a id="super_imut_id_v1_tts_by_zozi_atul_azimi"></a>
#### ZOZ Super Imut ID v1 (Expressive Cute Anime-Style TTS)

- **Kepribadian (*Personality*):** Sangat ceria, penuh semangat, imut, dan ekspresif—berkarakter seperti AI companion bergaya anime/VTuber yang selalu antusias menyemangati pengguna.
- **Nada & Gaya Output (*Tone & Prosody*):** Nada tinggi yang manis, lincah, playful, dan penuh warna emosi (`noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`).
- **Kegunaan Utama (*Use Cases*):**
  - AI companion, karakter VTuber lokal, dan asisten desktop interaktif
  - Dubbing karakter animasi, konten kreatif TikTok/YouTube Shorts, dan gaming
  - Bot Discord / live-stream alert berbahasa Indonesia yang menghibur
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id_ID)`, `piper_version: 1.3.0`, `dataset: zoz_super_imut_id`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `onnx_file: zoz_super_imut_id.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_super_imut_id.onnx.json`](./configs/super_imut_id_v1_tts_by_zozi_atul_azimi/zoz_super_imut_id.onnx.json)
- **Unduh Bobot Model:** [**`super_imut_id_v1_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_id_v1_tts_by_zozi_atul_azimi.zip) (55.70 MB, SHA-256: `ecf99bc56d6052f0...`)

<a id="super_imut_id_v2_tts_by_zozi_atul_azimi"></a>
#### ZOZ Super Imut ID v2 (Upgraded Cute Indonesian TTS)

- **Kepribadian (*Personality*):** Versi penyempurnaan dari Super Imut ID v1: tetap super ceria, manis, dan menggemaskan, tetapi terasa lebih natural, matang secara pelafalan, dan lebih konsisten dalam kalimat panjang.
- **Nada & Gaya Output (*Tone & Prosody*):** Ceria, manis, dan artikulatif dengan transisi suku kata yang lebih mulus (`dataset: zoz_super_imut_id_v2`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`). Direkomendasikan sebagai versi utama karakter Super Imut ID.
- **Kegunaan Utama (*Use Cases*):**
  - Rekomendasi utama untuk AI companion & asisten virtual berkarakter imut berbahasa Indonesia
  - Narasi cerita ringan, dialog NPC game, dan konten hiburan anak muda
  - Sistem voice assistant offline ZOZ Router / desktop assistant
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.3.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (id_ID)`, `piper_version: 1.3.0`, `dataset: zoz_super_imut_id_v2`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `onnx_file: zoz_super_imut_id_v2.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_super_imut_id_v2.onnx.json`](./configs/super_imut_id_v2_tts_by_zozi_atul_azimi/zoz_super_imut_id_v2.onnx.json)
- **Unduh Bobot Model:** [**`super_imut_id_v2_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_id_v2_tts_by_zozi_atul_azimi.zip) (55.71 MB, SHA-256: `69c6eb2bcbbe7611...`)

### 2. Neural TTS — Suara Bahasa Inggris AS (3 Model)

<a id="stanford_en_tts_by_zozi_atul_azimi"></a>
#### ZOZ Stanford EN (Academic US English TTS)

- **Kepribadian (*Personality*):** Intelektual, berwibawa, objektif, dan kredibel—seperti dosen universitas ternama, peneliti AI, atau pembicara kuliah akademik internasional.
- **Nada & Gaya Output (*Tone & Prosody*):** Bahasa Inggris Amerika (`en-us`) yang jernih, tenang, dan sangat stabil (`noise_scale: 0.42`, `length_scale: 1.02`, `noise_w: 0.75`), dilengkapi pemetaan `vowel_clusters` dan `phoneme_counts` untuk kejelasan istilah ilmiah.
- **Kegunaan Utama (*Use Cases*):**
  - Membacakan paper ilmiah (arXiv, jurnal), dokumentasi teknis, dan esai berbahasa Inggris
  - Narasi kursus online (MOOC), presentasi riset, dan video edukasi STEM
  - Latihan mendengarkan (listening practice) aksen akademik Amerika Serikat
  - Asisten riset AI berbahasa Inggris yang profesional dan fokus
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.5.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (en-us)`, `piper_version: 1.5.0`, `dataset: zoz_stanford_en`, `noise_scale: 0.42`, `length_scale: 1.02`, `noise_w: 0.75`, `hop_length: 256`, `onnx_file: zoz_stanford_en.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_stanford_en.onnx.json`](./configs/stanford_en_tts_by_zozi_atul_azimi/zoz_stanford_en.onnx.json)
- **Unduh Bobot Model:** [**`stanford_en_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/stanford_en_tts_by_zozi_atul_azimi.zip) (55.65 MB, SHA-256: `835d449cc7c4cf17...`)

<a id="super_imut_en_v1_tts_by_zozi_atul_azimi"></a>
#### ZOZ Super Imut EN (Model v1.0 — Cute English TTS)

- **Kepribadian (*Personality*):** Ceria, imut, ekspresif, dan energik dalam Bahasa Inggris—versi klasik karakter Super Imut untuk dialog ringan dan hiburan lintas bahasa.
- **Nada & Gaya Output (*Tone & Prosody*):** Bahasa Inggris AS (`en-us`) bernada manis, ringan, dan dinamis (`noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, Piper v1.0.0 dengan 154 phoneme IDs).
- **Kegunaan Utama (*Use Cases*):**
  - Karakter AI companion & game berbahasa Inggris dengan runtime Piper 1.0 / legacy
  - Konten kreatif pendek, pengisi suara maskot, dan percakapan santai
  - Eksperimen perbandingan kualitas suara antara build Piper 1.0 vs Piper 1.5
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.0.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (en-us, 154 phonemes)`, `piper_version: 1.0.0`, `dataset: zoz_super_imut_en`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `onnx_file: zoz_super_imut_en.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`zoz_super_imut_en.onnx.json`](./configs/super_imut_en_v1_tts_by_zozi_atul_azimi/zoz_super_imut_en.onnx.json)
- **Unduh Bobot Model:** [**`super_imut_en_v1_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_en_v1_tts_by_zozi_atul_azimi.zip) (55.72 MB, SHA-256: `c0781100541ff6af...`)

<a id="super_imut_en_piper15_tts_by_zozi_atul_azimi"></a>
#### ZOZ Super Imut EN (Piper v1.5 — Modern Packaged Cute TTS)

- **Kepribadian (*Personality*):** Tetap ceria, manis, dan penuh semangat seperti Super Imut EN, namun dilatih & dikemas ulang untuk standar Piper v1.5 agar lebih responsif dan siap produksi modern.
- **Nada & Gaya Output (*Tone & Prosody*):** Ceria & lincah (`noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`), cakupan fonem lebih luas (166 phoneme IDs + `phoneme_counts` + `hop_length: 256`) untuk pelafalan kata Inggris yang lebih akurat.
- **Kegunaan Utama (*Use Cases*):**
  - Rekomendasi utama untuk aplikasi Piper v1.5+ yang membutuhkan suara Inggris imut & ceria
  - Asisten AI bilingual (dipasangkan dengan `super_imut_id_v2_tts_by_zozi_atul_azimi.zip`)
  - Voice-over konten internasional, game, dan asisten desktop modern
- **Arsitektur & Kuantisasi:** `Piper VITS ONNX (v1.5.0)` — `FP32 ONNX (22,050 Hz)`
- **Spesifikasi Teknis:** `sample_rate_hz: 22050`, `num_speakers: 1`, `phoneme_type: espeak (en-us, 166 phonemes)`, `piper_version: 1.5.0`, `noise_scale: 0.667`, `length_scale: 1.0`, `noise_w: 0.8`, `hop_length: 256`, `onnx_file: model.onnx (60.57 MB)`
- **File Konfigurasi / Kode di Repo:** [`model.onnx.json`](./configs/super_imut_en_piper15_tts_by_zozi_atul_azimi/model.onnx.json)
- **Unduh Bobot Model:** [**`super_imut_en_piper15_tts_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/super_imut_en_piper15_tts_by_zozi_atul_azimi.zip) (55.72 MB, SHA-256: `c62ed206393e0cb3...`)

### 3. TTS Text Normalizer — Pra-Pemroses Naskah (1 Model)

<a id="tts_normalizer_int8_by_zozi_atul_azimi"></a>
#### ZOZ TTS Normalizer INT8 (Seq2Seq Text-to-Spoken Preprocessor)

- **Kepribadian (*Personality*):** Teliti, disiplin, dan sistematis—bertindak sebagai 'editor naskah di balik layar' yang memastikan setiap angka, simbol, singkatan, mata uang, dan tanggal dibaca secara manusiawi sebelum masuk ke mesin TTS.
- **Nada & Gaya Output (*Tone & Prosody*):** Netral, baku-natural, dan sesuai kaidah pelafalan lisan (contoh mengubah `Rp 150.000`, `28/12/2026`, atau `dr.` menjadi bentuk kata yang mulus diucapkan tanpa membuat suara TTS tersendat).
- **Kegunaan Utama (*Use Cases*):**
  - Tahap pra-pemrosesan wajib sebelum mengirim teks mentah ke 10 model Piper TTS ZOZ
  - Normalisasi otomatis angka, mata uang, persen, satuan, tanggal, waktu, dan singkatan
  - Mencegah salah baca pada berita finansial, pesan WhatsApp, faktur, dan notifikasi sistem
  - Berjalan 100% offline di CPU/Edge berkat kuantisasi ONNX INT8
- **Arsitektur & Kuantisasi:** `mT5 Encoder-Decoder ONNX (MT5ForConditionalGeneration)` — `Dynamic QUInt8 INT8 (Per-Channel)`
- **Spesifikasi Teknis:** `d_model: 512`, `d_ff: 1024`, `encoder_layers: 8`, `decoder_layers: 8`, `attention_heads: 6`, `vocab_size: 133747`, `quantization: ONNX Runtime QUInt8 (encoder 83.8 MB, decoder 156.2 MB, decoder_with_past 153.1 MB)`
- **File Konfigurasi / Kode di Repo:** [`config.json`](./configs/tts_normalizer_int8_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/tts_normalizer_int8_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/tts_normalizer_int8_by_zozi_atul_azimi/ort_config.json), [`special_tokens_map.json`](./configs/tts_normalizer_int8_by_zozi_atul_azimi/special_tokens_map.json), [`tokenizer_config.json`](./configs/tts_normalizer_int8_by_zozi_atul_azimi/tokenizer_config.json)
- **Unduh Bobot Model:** [**`tts_normalizer_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/tts_normalizer_int8_by_zozi_atul_azimi.zip) (328.06 MB, SHA-256: `97a15211db56da7b...`)

### 4. Speech-to-Text — Whisper Pro ID–EN & Android Resonant Brain (4 Paket)

<a id="whisper_pro_v1_id_en_int8_by_zozi_atul_azimi"></a>
#### ZOZ Whisper Pro v1 ID–EN INT8 (Indonesian-First Offline STT)

- **Kepribadian (*Personality*):** Pendengar yang fokus, akurat, dan berorientasi Bahasa Indonesia—dirancang sebagai notulis digital cepat yang langsung memprioritaskan percakapan Bahasa Indonesia tanpa ragu menebak bahasa.
- **Nada & Gaya Output (*Tone & Prosody*):** Transkripsi literal, rapi, dan presisi (`language: indonesian`, `task: transcribe`, 80 mel bins, 16 kHz) untuk meminimalkan kesalahan deteksi bahasa pada audio pendek atau lingkungan agak bising.
- **Kegunaan Utama (*Use Cases*):**
  - Transkripsi cepat percakapan, dikte suara, dan rapat berbahasa Indonesia secara offline
  - Input suara (Voice-to-Text) untuk perintah asisten lokal dan aplikasi keyboard suara
  - Pembuatan subtitle (SRT/VTT) video & podcast berbahasa Indonesia tanpa biaya API cloud
- **Arsitektur & Kuantisasi:** `Whisper Encoder-Decoder ONNX (12 Enc / 6 Dec Layers, d_model=768)` — `Dynamic QUInt8 INT8 (16 kHz Audio)`
- **Spesifikasi Teknis:** `d_model: 768`, `encoder_layers: 12`, `decoder_layers: 6`, `attention_heads: 12`, `sampling_rate_hz: 16000`, `num_mel_bins: 80`, `default_language: indonesian`, `onnx_files: encoder 88.45 MB + decoder 131.59 MB + decoder_with_past 124.74 MB`
- **File Konfigurasi / Kode di Repo:** [`config.json`](./configs/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi/ort_config.json), [`preprocessor_config.json`](./configs/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi/preprocessor_config.json), [`special_tokens_map.json`](./configs/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi/special_tokens_map.json)
- **Unduh Bobot Model:** [**`whisper_pro_v1_id_en_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v1_id_en_int8_by_zozi_atul_azimi.zip) (267.96 MB, SHA-256: `d07a593cef4bd5b1...`)

<a id="whisper_pro_v2_id_en_int8_by_zozi_atul_azimi"></a>
#### ZOZ Whisper Pro v2 ID–EN INT8 (Auto-Detect Bilingual STT)

- **Kepribadian (*Personality*):** Pendengar bilingual yang cerdas, fleksibel, dan adaptif—memahami gaya bicara modern Indonesia yang sering mencampur istilah Bahasa Inggris (code-switching / 'Jaksel' & istilah teknis IT).
- **Nada & Gaya Output (*Tone & Prosody*):** Objektif, responsif, dan otomatis mendeteksi bahasa (`language: null`, bobot fine-tuning v2 terpisah dengan SpecAugment halus `mask_feature_prob: 0.04`, `mask_time_prob: 0.05`).
- **Kegunaan Utama (*Use Cases*):**
  - Transkripsi rapat teknologi, kuliah, dan podcast campuran Indonesia–Inggris
  - Input suara asisten AI lintas bahasa tanpa pengguna harus mengganti tombol bahasa
  - Pipeline penerjemahan suara real-time (dipasangkan dengan `nllb_pruned_id_en_int8_by_zozi_atul_azimi.zip`)
- **Arsitektur & Kuantisasi:** `Whisper Encoder-Decoder ONNX (12 Enc / 6 Dec Layers, d_model=768)` — `Dynamic QUInt8 INT8 (16 kHz Audio)`
- **Spesifikasi Teknis:** `d_model: 768`, `encoder_layers: 12`, `decoder_layers: 6`, `attention_heads: 12`, `sampling_rate_hz: 16000`, `num_mel_bins: 80`, `default_language: auto-detect (null)`, `onnx_files: encoder 88.45 MB + decoder 131.59 MB + decoder_with_past 124.74 MB`
- **File Konfigurasi / Kode di Repo:** [`config.json`](./configs/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi/ort_config.json), [`preprocessor_config.json`](./configs/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi/preprocessor_config.json), [`special_tokens_map.json`](./configs/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi/special_tokens_map.json)
- **Unduh Bobot Model:** [**`whisper_pro_v2_id_en_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_id_en_int8_by_zozi_atul_azimi.zip) (267.63 MB, SHA-256: `f01588dec2b00181...`)

<a id="whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi"></a>
#### ZOZ Whisper Pro v2 + Resonant Brain Android (Full Bundle)

- **Kepribadian (*Personality*):** Pendengar personal yang terus belajar dan mengingat cara bicara pemiliknya—bukan sekadar STT statis, melainkan 'otak pendengaran adaptif' di HP Android yang belajar seketika dari koreksi pengguna tanpa GPU maupun cloud.
- **Nada & Gaya Output (*Tone & Prosody*):** Presisi personal & makin akurat seiring pemakaian: menggunakan *Full-Field Resonance Logit Boosting* (`applyResonantBoost`, `14.534` fragmen memori awal, `gateScale: 3.804`, `minSim: 0.55`) dan pembelajaran instan `learnFromSurprise()` langsung ke penyimpanan lokal HP.
- **Kegunaan Utama (*Use Cases*):**
  - Paket lengkap siap pakai (all-in-one) untuk aplikasi Android STT offline (`com.zoz.z21router.stt`)
  - Mengenali nama orang, istilah lokal/daerah, jargon khusus, dan aksen unik pengguna setelah 1 kali koreksi
  - Integrasi langsung melalui `ZozResonantBrain.kt` & `INTEGRATION_GUIDE.txt` (juga tersedia di folder `android/` repo ini)
- **Arsitektur & Kuantisasi:** `Whisper Pro v2 ONNX INT8 + ZRBN v2 Resonant Memory (Kotlin)` — `ONNX QUInt8 + FP16 Resonant Memory (14,534 Fragments)`
- **Spesifikasi Teknis:** `base_model: Whisper Pro v2 INT8 (identical ONNX weights)`, `resonant_format: ZRBN v2 (8.27 MB binary)`, `audio_dim: 768`, `key_dim: 64`, `vocab_size: 52000`, `preloaded_fragments: 14534`, `min_similarity: 0.55`, `temperature: 0.05`, `gate_scale: 3.804`, `includes: Full Whisper v2 ONNX + resonant_brain_v2.bin + ZozResonantBrain.kt + INTEGRATION_GUIDE.txt`
- **File Konfigurasi / Kode di Repo:** [`INTEGRATION_GUIDE.txt`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/INTEGRATION_GUIDE.txt), [`config.json`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/ort_config.json), [`preprocessor_config.json`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/preprocessor_config.json), [`special_tokens_map.json`](./configs/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi/special_tokens_map.json)
- **Unduh Bobot Model:** [**`whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi.zip) (275.21 MB, SHA-256: `de6befe627aff09f...`)

<a id="whisper_pro_v2_resonant_brain_addon_by_zozi_atul_azimi"></a>
#### ZOZ Resonant Brain v2 Compact Add-On (Android Lightweight)

- **Kepribadian (*Personality*):** Versi ringan & hemat RAM dari Resonant Brain—cocok untuk pengembang yang sudah mengunduh `whisper_pro_v2_id_en_int8_by_zozi_atul_azimi.zip` dan hanya ingin menambahkan modul memori adaptif berukuran mini.
- **Nada & Gaya Output (*Tone & Prosody*):** Cepat, ringan, dan hemat komputasi (1.389 fragmen memori dasar, `gateScale: 3.526`, `minSim: 0.55`) sehingga latensi boost per token sangat rendah bahkan di HP Android kelas entry-level. *(Catatan: untuk kode Kotlin terbaru, gunakan `android/ZozResonantBrain.kt` di repositori ini.)*
- **Kegunaan Utama (*Use Cases*):**
  - Tambahan (add-on) hemat kuota bagi pengguna yang sudah memiliki file ONNX Whisper Pro v2
  - Perangkat Android dengan RAM/penyimpanan sangat terbatas yang membutuhkan inferensi super ringan
  - Basis eksperimen memori resonan kustom mulai dari profil fragmen yang ramping
- **Arsitektur & Kuantisasi:** `ZRBN v2 Resonant Memory Module + Kotlin Engine` — `FP16 Resonant Memory (1,389 Fragments, 6.10 MB ZIP)`
- **Spesifikasi Teknis:** `resonant_format: ZRBN v2 (6.62 MB binary)`, `audio_dim: 768`, `key_dim: 64`, `vocab_size: 52000`, `preloaded_fragments: 1389`, `min_similarity: 0.55`, `temperature: 0.05`, `gate_scale: 3.526`, `includes: resonant_brain_v2.bin + ZozResonantBrain.kt`
- **File Konfigurasi / Kode di Repo:** [`android/ZozResonantBrain.kt`](./android/ZozResonantBrain.kt)
- **Unduh Bobot Model:** [**`whisper_pro_v2_resonant_brain_addon_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_resonant_brain_addon_by_zozi_atul_azimi.zip) (6.10 MB, SHA-256: `58e059ce35b12a12...`)

### 5. Neural Machine Translation — NLLB-200 ID ↔ EN (2 Model)

<a id="nllb_optimal_id_en_int8_by_zozi_atul_azimi"></a>
#### ZOZ NLLB-200 Optimal ID ↔ EN INT8 (Full-Vocab Translator)

- **Kepribadian (*Personality*):** Penerjemah profesional yang kaya kosakata, cermat menjaga nuansa makna, dan tetap mempertahankan kosakata multibahasa lengkap (256.206 token)—ideal untuk dokumen penting yang menuntut kualitas terjemahan maksimal.
- **Nada & Gaya Output (*Tone & Prosody*):** Baku, luwes, akurat secara kontekstual, dan mampu menangani istilah serapan/multibahasa tanpa kehilangan detail (Encoder 399.8 MB + Decoder 700.4 MB + KV-Cache Decoder 676.1 MB).
- **Kegunaan Utama (*Use Cases*):**
  - Terjemahan dokumen resmi, jurnal ilmiah, artikel panjang, dan dokumentasi teknis ID ↔ EN secara 100% offline
  - Server terjemahan privat lokal (intranet sekolah, kampus, atau perusahaan) tanpa mengirim data sensitif ke cloud
  - Rekomendasi utama untuk PC/laptop/server dengan RAM memadai yang mengutamakan kualitas terjemahan tertinggi
- **Arsitektur & Kuantisasi:** `M2M100 / NLLB-200 Encoder-Decoder ONNX (12+12 Layers, d_model=1024)` — `Dynamic QUInt8 INT8 (Full 256,206 Vocab)`
- **Spesifikasi Teknis:** `d_model: 1024`, `encoder_layers: 12`, `decoder_layers: 12`, `attention_heads: 16`, `ffn_dim: 4096`, `vocab_size: 256206`, `max_position_embeddings: 1024`, `language_codes: eng_Latn ↔ ind_Latn (+200 NLLB tokens retained)`
- **File Konfigurasi / Kode di Repo:** [`config.json`](./configs/nllb_optimal_id_en_int8_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/nllb_optimal_id_en_int8_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/nllb_optimal_id_en_int8_by_zozi_atul_azimi/ort_config.json), [`special_tokens_map.json`](./configs/nllb_optimal_id_en_int8_by_zozi_atul_azimi/special_tokens_map.json), [`tokenizer_config.json`](./configs/nllb_optimal_id_en_int8_by_zozi_atul_azimi/tokenizer_config.json)
- **Unduh Bobot Model:** [**`nllb_optimal_id_en_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/nllb_optimal_id_en_int8_by_zozi_atul_azimi.zip) (1.47 GB (1,508.94 MB), SHA-256: `3a61e971263613b0...`)

<a id="nllb_pruned_id_en_int8_by_zozi_atul_azimi"></a>
#### ZOZ NLLB-200 Pruned ID ↔ EN INT8 (Fast Lightweight Translator)

- **Kepribadian (*Personality*):** Penerjemah spesialis Indonesia–Inggris yang gesit, efisien, dan langsung ke inti—memangkas token bahasa lain yang tidak terpakai sehingga jauh lebih ringan (~473 MB lebih hemat) dan cepat merespons.
- **Nada & Gaya Output (*Tone & Prosody*):** Natural, ringkas, responsif, dan terfokus khusus pada pasangan bahasa `eng_Latn` ↔ `ind_Latn` (`vocab_size: 136.126`, hemat memori embedding & softmax).
- **Kegunaan Utama (*Use Cases*):**
  - Terjemahan offline real-time di laptop spesifikasi menengah, mini-PC, atau perangkat mobile/edge high-end
  - Penerjemahan chat, subtitle film/video, dan transkrip Whisper Pro secara cepat
  - Alternatif hemat ruang penyimpanan (~1.01 GB ZIP vs ~1.47 GB) dengan arsitektur Transformer 12+12 layer yang tetap utuh
- **Arsitektur & Kuantisasi:** `M2M100 / NLLB-200 Vocab-Pruned ONNX (12+12 Layers, d_model=1024)` — `Dynamic QUInt8 INT8 (Pruned 136,126 Vocab — ~31% Smaller)`
- **Spesifikasi Teknis:** `d_model: 1024`, `encoder_layers: 12`, `decoder_layers: 12`, `attention_heads: 16`, `ffn_dim: 4096`, `vocab_size: 136126`, `language_codes: eng_Latn ↔ ind_Latn (dedicated pruned vocab)`
- **File Konfigurasi / Kode di Repo:** [`config.json`](./configs/nllb_pruned_id_en_int8_by_zozi_atul_azimi/config.json), [`generation_config.json`](./configs/nllb_pruned_id_en_int8_by_zozi_atul_azimi/generation_config.json), [`ort_config.json`](./configs/nllb_pruned_id_en_int8_by_zozi_atul_azimi/ort_config.json), [`special_tokens_map.json`](./configs/nllb_pruned_id_en_int8_by_zozi_atul_azimi/special_tokens_map.json), [`tokenizer_config.json`](./configs/nllb_pruned_id_en_int8_by_zozi_atul_azimi/tokenizer_config.json)
- **Unduh Bobot Model:** [**`nllb_pruned_id_en_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/nllb_pruned_id_en_int8_by_zozi_atul_azimi.zip) (1.01 GB (1,035.88 MB), SHA-256: `8298bd73bba432e6...`)

### 6. Vision-Language Model — Screen VLM Agent (1 Model)

<a id="screen_vlm_int8_by_zozi_atul_azimi"></a>
#### ZOZ Screen VLM INT8 (Offline GUI Vision & Agentic Tool-Calling Model)

- **Kepribadian (*Personality*):** Pengamat layar yang tajam, analitis, dan berorientasi aksi—mampu 'melihat' tampilan antarmuka aplikasi/desktop, mengenali elemen tombol dan koordinat kotak (`<|box_start|>`), serta merencanakan eksekusi fungsi otomatis (`<tool_call>`).
- **Nada & Gaya Output (*Tone & Prosody*):** Teknis, terstruktur, dan siap-mesin (ChatML `<|im_start|>...<|im_end|>`, mendukung pemanggilan fungsi terstruktur via tag XML `<tool_call>{"name": ..., "arguments": ...}</tool_call>`).
- **Kegunaan Utama (*Use Cases*):**
  - Otomatisasi antarmuka (GUI Agent) di desktop maupun Android untuk membaca layar dan menekan elemen UI
  - Asisten layar offline: menjelaskan isi tangkapan layar, membaca teks (OCR kontekstual), dan menganalisis error UI
  - Agentic workflow lokal dengan tool-calling JSON terstruktur tanpa mengirim screenshot pribadi ke server cloud
  - Aksesibilitas visual untuk mendeskripsikan tampilan layar secara privat di perangkat
- **Arsitektur & Kuantisasi:** `Qwen2-VL Family Split ONNX (Vision Projector + Decoder + FP16 Embeds)` — `INT8 ONNX + FP16 Token Embeddings (131k Context)`
- **Spesifikasi Teknis:** `tokenizer_class: Qwen2Tokenizer (model_max_length: 131,072)`, `special_vision_tokens: <|vision_start|>, <|vision_end|>, <|box_start|>, <|box_end|>, <|object_ref_start|>, <|quad_start|>`, `tool_calling: Native XML <tool_call> JSON format (see configs/screen_vlm_int8_by_zozi_atul_azimi/chat_template.jinja)`, `components: screen_vision_projector_int8.onnx (89.56 MB) + screen_decoder_int8.onnx (472.89 MB) + embed_tokens_fp16.npy (259.66 MB)`
- **File Konfigurasi / Kode di Repo:** [`chat_template.jinja`](./configs/screen_vlm_int8_by_zozi_atul_azimi/chat_template.jinja), [`special_tokens_map.json`](./configs/screen_vlm_int8_by_zozi_atul_azimi/special_tokens_map.json), [`tokenizer_config.json`](./configs/screen_vlm_int8_by_zozi_atul_azimi/tokenizer_config.json)
- **Unduh Bobot Model:** [**`screen_vlm_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/screen_vlm_int8_by_zozi_atul_azimi.zip) (574.03 MB, SHA-256: `8f256289176b7ee7...`)

### 7. Multilingual Semantic Embedding — E5-Small ID–EN (1 Model)

<a id="e5_small_id_en_int8_by_zozi_atul_azimi"></a>
#### ZOZ E5-Small ID–EN INT8 (Fast Multilingual Semantic Embedder)

- **Kepribadian (*Personality*):** Pustakawan dan pemeta makna super cepat—tidak berbicara dengan kata-kata, melainkan menerjemahkan kalimat Indonesia maupun Inggris menjadi vektor makna 384-dimensi yang presisi secara semantik.
- **Nada & Gaya Output (*Tone & Prosody*):** Matematis, objektif, konsisten, dan super responsif (latensi milidetik di CPU, mendukung pencarian lintas bahasa ID ↔ EN karena berbagi ruang vektor semantik yang sama).
- **Kegunaan Utama (*Use Cases*):**
  - Pencarian semantik (Semantic Search) & sistem RAG lokal untuk dokumen Bahasa Indonesia dan Inggris
  - Klasifikasi teks cepat, deteksi konten/iklan on-device (seperti mesin rekomendasi lokal ZOZ AdShield E5)
  - Pencocokan kemiripan dokumen, deduplikasi teks, dan pengelompokan topik (clustering)
  - Reranking / memori jangka panjang untuk asisten AI lokal di HP, browser, maupun desktop
- **Arsitektur & Kuantisasi:** `BERT / Multilingual-E5-Small ONNX (12 Layers, 384-dim, Mean Pooling + L2 Norm)` — `Dynamic QUInt8 INT8 (86.18 MB ZIP / 112.85 MB ONNX)`
- **Spesifikasi Teknis:** `architecture: BertModel + XLMRobertaTokenizer (vocab 250,037)`, `hidden_size_dim: 384`, `num_hidden_layers: 12`, `num_attention_heads: 12`, `max_length: 512`, `pooling: mean + L2 Normalize (cosine similarity ready)`, `onnx_file: model_quantized.onnx (112.85 MB)`
- **File Konfigurasi / Kode di Repo:** [`1_Pooling/config.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/1_Pooling/config.json), [`config.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/config.json), [`modules.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/modules.json), [`ort_config.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/ort_config.json), [`sentence_bert_config.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/sentence_bert_config.json), [`special_tokens_map.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/special_tokens_map.json), [`tokenizer_config.json`](./configs/e5_small_id_en_int8_by_zozi_atul_azimi/tokenizer_config.json)
- **Unduh Bobot Model:** [**`e5_small_id_en_int8_by_zozi_atul_azimi.zip`**](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/e5_small_id_en_int8_by_zozi_atul_azimi.zip) (86.18 MB, SHA-256: `950fd669d362ff40...`)

## Cara Menjalankan & Mengintegrasikan Model

### A. Menjalankan Model Suara Piper TTS (CLI / Python)

```bash
pip install piper-tts

# Contoh 1: Suara Wanita Lembut (Abigail v3)
echo "Halo, ini adalah suara neural offline hasil fine-tuning Zozi Atul Azimi." | \
  piper --model zoz_abigail_id.onnx --output_file abigail_v3.wav

# Contoh 2: Suara Akademik Bahasa Inggris (Stanford EN)
echo "Welcome to an offline neural speech synthesis demo powered by ONNX." | \
  piper --model zoz_stanford_en.onnx --output_file stanford_en.wav
```

### B. Menjalankan Model ONNX INT8 (Whisper Pro, NLLB-200, mT5 Normalizer, E5-Small)

```bash
pip install onnxruntime transformers optimum[onnxruntime] sentencepiece
```

```python
# Contoh Terjemahan Offline dengan NLLB-200 Pruned ID <-> EN INT8
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

model_dir = "./zoz_nllb_pruned_id_en_int8"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = ORTModelForSeq2SeqLM.from_pretrained(
    model_dir,
    encoder_file_name="encoder_model_quantized.onnx",
    decoder_file_name="decoder_model_quantized.onnx",
    decoder_with_past_file_name="decoder_with_past_model_quantized.onnx",
)

tokenizer.src_lang = "ind_Latn"
inputs = tokenizer("Kecerdasan buatan offline menjaga privasi pengguna.", return_tensors="pt")
out = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"))
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

### C. Integrasi Android Whisper Pro v2 + `ZozResonantBrain.kt`

Kode lengkap engine memori resonan Android tersedia langsung di [`android/ZozResonantBrain.kt`](./android/ZozResonantBrain.kt) bersama panduan [`android/INTEGRATION_GUIDE.txt`](./android/INTEGRATION_GUIDE.txt):

1. Ekstrak [`whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi.zip`](https://github.com/Zozi0999/ai-fine-tuned-by-zozi-atul-azimi/releases/download/v1.0.0/whisper_pro_v2_resonant_android_full_by_zozi_atul_azimi.zip) ke `app/src/main/assets/models/zoz_whisper_pro_id_en_int8/`.
2. Salin [`android/ZozResonantBrain.kt`](./android/ZozResonantBrain.kt) ke package STT proyek Android Anda (`com.zoz.z21router.stt`).
3. Muat dan gunakan di loop dekoder Whisper:
   ```kotlin
   val brain = ZozResonantBrain.load(context)
   val audioSig = brain.computeAudioSig(encHidden, activeFrames)
   // Di dalam loop dekoder sebelum argmax:
   brain.applyResonantBoost(logits, audioSig, prevToken)
   // Saat pengguna mengoreksi teks hasil transkrip (belajar instan tanpa GPU):
   brain.learnFromSurprise(audioSig, correctedTokens)
   ```

## Verifikasi Integritas File (SHA-256)

Setiap arsip ZIP pada Release `v1.0.0` tercatat lengkap di [`SHA256SUMS.txt`](./SHA256SUMS.txt). Setelah mengunduh file ZIP, verifikasi integritasnya dengan:

**Windows (PowerShell):**
```powershell
Get-FileHash .\abigail_id_v3_tts_by_zozi_atul_azimi.zip -Algorithm SHA256
```

**Linux / macOS:**
```bash
sha256sum -c --ignore-missing SHA256SUMS.txt
```

## Struktur Repositori & Lisensi Upstream

```text
ai-fine-tuned-by-zozi-atul-azimi/
├── README.md                  # Dokumentasi lengkap kepribadian, nada, & kegunaan 19 paket model
├── models_catalog.json        # Katalog terstruktur (JSON) lengkap dengan URL unduh & SHA-256
├── SHA256SUMS.txt             # Daftar checksum SHA-256 seluruh arsip Release v1.0.0
├── android/
│   ├── ZozResonantBrain.kt    # Engine Resonant Memory adaptif on-device untuk Android
│   └── INTEGRATION_GUIDE.txt  # Panduan integrasi cepat Android Whisper Pro v2
└── configs/                   # File konfigurasi JSON, tokens.txt, & chat_template.jinja asli tiap model
    ├── tts_andre_id_by_zozi_atul_azimi/
    ├── abigail_id_v1_tts_by_zozi_atul_azimi/
    ├── abigail_id_v3_tts_by_zozi_atul_azimi/
    ├── dea_id_tts_by_zozi_atul_azimi/
    ├── ...
    └── e5_small_id_en_int8_by_zozi_atul_azimi/
```

### Atribusi & Lisensi Model Dasar (Upstream)

Model-model dalam repositori ini merupakan hasil *fine-tuning*, adaptasi domain Indonesia–Inggris, *pruning*, dan kuantisasi ONNX oleh **Zozi Atul Azimi** di atas berbagai arsitektur sumber terbuka. Penggunaan komersial maupun non-komersial wajib mematuhi lisensi masing-masing arsitektur dasarnya:

| Keluarga Model | Arsitektur / Proyek Dasar | Lisensi Upstream |
|---|---|---|
| Neural TTS Voices (10 Model) | Piper TTS / VITS (`rhasspy/piper`) | MIT License |
| TTS Normalizer INT8 | Google mT5 (`google-research/multilingual-t5`) | Apache-2.0 |
| Whisper Pro v1/v2 & Resonant Android | OpenAI Whisper (`openai/whisper`) + ZOZ Resonant Brain | MIT License |
| NLLB-200 Optimal & Pruned INT8 | Meta AI NLLB-200 (`facebook/nllb-200`) | CC-BY-NC-4.0 (Non-Commercial) |
| Screen VLM INT8 | Qwen2-VL Family (`Qwen`) | Apache-2.0 / Qwen License |
| E5-Small ID–EN INT8 | Microsoft Multilingual-E5 (`intfloat/multilingual-e5-small`) | MIT License |

---

Dibuat & dikurasi oleh **Zozi Atul Azimi** ([@Zozi0999](https://github.com/Zozi0999)) · Portofolio: [zozdocs.com](https://zozdocs.com)
