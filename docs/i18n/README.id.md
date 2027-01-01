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

## Model adalah teks, bukan kode

Kebanyakan server memerlukan kode program baru untuk setiap keluarga model. MojoServe hanya mengenal langkah matematika sederhana. Teks pendek, yaitu resep, menyebutkan langkah mana yang dipakai model dan urutannya.

1. **Membaca file model.** Nama dan ukuran tabel menunjukkan sebagian besar rancangannya.
2. **Menguji yang tidak disebutkan file.** Setiap pilihan dicoba pada teks pendek, lalu yang prediksinya terbaik dipakai.
3. **Menyimpan resep.** Resep yang sama berjalan di prosesor dan di kartu grafis.

Dari Qwen2 ke Qwen3 hanya dua baris:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

Jadi keluarga baru dapat berjalan tanpa menunggu kami, dan setiap langkah yang kami percepat membantu semua model yang memakainya. Hanya jenis perhitungan baru yang memerlukan kode baru. [Cara model baru mulai berjalan](../new-models.md)

Token per detik pada Jetson Orin Nano Super dengan `--gpu`:

| Model | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Lebih cepat, 8 👤 |
|---|---|---|---|---|---|
| Qwen2.5 0.5B | **88** | 68 | **648** | 219 | **2.9x** |
| Qwen3.5 0.8B | **50** | 30 | **289** | 144 | **2.0x** |
| Qwen3 0.6B | **65** | 38 | **342** | 179 | **1.9x** |
| Llama 3.2 1B | **40** | 34 | **305** | 254 | **1.2x** |
| Granite 4 350M | **98** | 56 | **644** | 275 | **2.3x** |
| Gemma 3 270M | **119** | 87 | **739** | 228 | **3.2x** |
| LFM2 350M | **113** | 66 | **733** | 344 | **2.1x** |
| Granite 4 hybrid 350M | **77** | 62 | **396** | 149 | **2.6x** |
| Falcon-H1 0.5B | **53** | 38 | **280** | 128 | **2.1x** |

## Mulai cepat

Anda memerlukan komputer 64-bit dengan Linux, Windows, atau macOS, berprosesor Intel, AMD, atau ARM, dan model dalam format GGUF. Perintah berikut untuk Linux dan macOS dan mengunduh model kecil. [Windows dan cara pemasangan lain](../install.md)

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
- [Model baru](../new-models.md): cara menjalankan model yang belum pernah dilihat MojoServe
- [Pengembangan](../development.md): pengujian, pemeriksaan, struktur
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Batasan

Kartu grafis dan keluarga model selain Qwen2 memerlukan versi 0.4.0. Versi ini belum dirilis, tetapi Anda dapat membangunnya dari repositori ini. Belum ada model di atas 3B yang diuji. Tidak ada kata sandi atau batas pemakaian, jadi pasang proxy di depannya sebelum dibuka ke internet.

## Lisensi

[MIT](../../LICENSE)

<sub>Ini adalah terjemahan. Jika ada perbedaan, versi bahasa Inggris yang berlaku.</sub>
