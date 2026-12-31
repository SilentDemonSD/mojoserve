<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Menjalankan model bahasa dengan cepat di CPU biasa atau kartu grafis NVIDIA.</b><br>Satu program kecil dengan API bergaya OpenAI dan obrolan web di dalamnya. Tidak perlu memasang hal lain.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <b>Bahasa&nbsp;Indonesia</b></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 pengguna sekaligus: 2,5 kali kecepatan llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 pengguna: 1,8 kali kecepatan llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Kata pertama untuk teks panjang: setengah waktu tunggu llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Memori dengan 8 pengguna: 44% lebih sedikit daripada llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4-bit, pada satu inti CPU, dibandingkan llama.cpp dalam mode hemat memori. <a href="../performance.md">Cara pengukuran</a></sub></p>

- **Makin ramai makin cepat.** Permintaan dihitung dalam langkah bersama, sehingga kecepatan total naik saat pengguna bertambah.
- **Kecil.** Memakai 402 MB memori saat menjawab 8 pengguna. Programnya hanya satu file 2 MB.
- **Juga di kartu grafis.** Dengan `--gpu`, 8 pengguna mendapat 2,1 kali kecepatan llama.cpp dengan CUDA. Perlu versi 0.4.0 atau lebih baru.
- **Akrab.** Mengikuti API chat OpenAI, termasuk streaming.
- **Siap pakai.** Obrolan web dan obrolan terminal sudah termasuk.

| Token per detik pada RTX 4060 Laptop, menurut jumlah pengguna | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| Token per detik pada Jetson Orin Nano Super, menurut jumlah pengguna | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## Mulai cepat

Anda memerlukan komputer 64-bit dengan Linux, Windows, atau macOS, berprosesor Intel, AMD, atau ARM, dan model Qwen2 atau Qwen2.5 dalam format GGUF. Perintah berikut untuk Linux dan macOS dan mengunduh model kecil. [Windows dan cara pemasangan lain](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Buka http://127.0.0.1:8000 untuk mengobrol, atau bertanya dari terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Sebutkan tiga buah."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="Obrolan web MojoServe" width="80%"></picture>
</p>

## Dokumentasi

- [Instalasi](../install.md): unduhan, Docker, membangun, opsi
- [Migrasi](../migration/README.md): dari llama.cpp, Ollama, vLLM, Python, atau API daring
- [API](../api.md): alamat, kolom permintaan, galat
- [Performa](../performance.md): hasil lengkap, akurasi, metode
- [Cara kerja](../how-it-works.md): yang membuatnya cepat dan kecil
- [Pengembangan](../development.md): pengujian, pemeriksaan, struktur
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Batasan

MojoServe hanya menjalankan model jenis Qwen2 di CPU atau satu kartu grafis NVIDIA, dan baru model 0.5B yang diuji. Tidak ada kata sandi atau batas pemakaian, jadi pasang proxy di depannya sebelum dibuka ke internet.

## Lisensi

[MIT](../../LICENSE)

<sub>Ini adalah terjemahan. Jika ada perbedaan, versi bahasa Inggris yang berlaku.</sub>
