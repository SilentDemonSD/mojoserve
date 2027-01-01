<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Sıradan bir işlemcide veya NVIDIA ekran kartında hızlı dil modeli sunumu.</b><br>OpenAI tarzı bir API ve web sohbeti içeren tek bir küçük program. Başka bir şey kurmak gerekmez.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <b>Türkçe</b> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="Aynı anda 8 kullanıcı: llama.cpp'nin 2,5 katı hız" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 kullanıcı: llama.cpp'nin 1,8 katı hız" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Uzun metinde ilk kelime: llama.cpp'nin yarısı kadar bekleme" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="8 kullanıcıyla bellek: llama.cpp'den %44 daha az" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 bit, tek işlemci çekirdeği; düşük bellek modundaki llama.cpp ile karşılaştırma. <a href="../performance.md">Nasıl ölçüldü</a></sub></p>

- **Birlikte daha hızlı.** İstekler ortak adımlarda hesaplanır, bu yüzden kullanıcı arttıkça toplam hız da artar.
- **Küçük.** 8 kullanıcıya yanıt verirken 402 MB bellek kullanır. Program 2 MB'lık tek bir dosyadır.
- **Ekran kartında da çalışır.** `--gpu` ile 8 kullanıcıda CUDA'lı llama.cpp'nin 2,1 katı hıza ulaşır. 0.4.0 veya daha yeni sürüm gerekir.
- **Tanıdık.** Akış dahil OpenAI sohbet API'sini izler.
- **Kullanıma hazır.** Web sohbeti ve terminal sohbeti birlikte gelir.

| RTX 4060 Laptop üzerinde saniyedeki token sayısı, kullanıcı sayısına göre | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## Modeller kod değil, metindir

Çoğu sunucu her model ailesi için yeni program kodu ister. MojoServe yalnızca basit matematik adımlarını bilir. Kısa bir metin olan tarif, modelin hangi adımları hangi sırayla kullandığını söyler.

1. **Model dosyasını okur.** Tabloların adları ve boyutları tasarımın çoğunu gösterir.
2. **Dosyanın söylemediğini dener.** Her seçeneği kısa bir metinde dener ve en iyi tahmin edeni tutar.
3. **Tarifi kaydeder.** Aynı tarif hem işlemcide hem ekran kartında çalışır.

Qwen2'den Qwen3'e geçiş iki satırdır:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

Böylece yeni bir aile bizi beklemeden çalışabilir ve hızlandırdığımız her adım onu kullanan tüm modellere yarar. Yalnızca yeni bir hesaplama türü yeni kod ister. [Yeni bir model nasıl çalışır hale gelir](../new-models.md)

Jetson Orin Nano Super üzerinde `--gpu` ile saniyedeki token sayısı:

| Model | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Hız, 8 👤 |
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

## Hızlı başlangıç

Intel, AMD veya ARM işlemcili, 64 bit Linux, Windows ya da macOS bilgisayar ve GGUF biçiminde bir model gerekir. Aşağıdaki komutlar Linux ve macOS içindir ve küçük bir model indirir. [Windows ve diğer kurulum yolları](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Sohbet için http://127.0.0.1:8000 adresini açın ya da terminalden sorun:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Üç meyve say."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="MojoServe web sohbeti" width="80%"></picture>
</p>

## Belgeler

- [Kurulum](../install.md): indirme, Docker, derleme, seçenekler
- [Geçiş](../migration/README.md): llama.cpp, Ollama, vLLM, Python veya çevrimiçi API'lerden
- [API](../api.md): adresler, istek alanları, hatalar
- [Performans](../performance.md): tüm sonuçlar, doğruluk, yöntem
- [Nasıl çalışır](../how-it-works.md): onu hızlı ve küçük yapan şeyler
- [Yeni modeller](../new-models.md): MojoServe'ün hiç görmediği bir model nasıl çalışır
- [Geliştirme](../development.md): testler, denetimler, proje yapısı
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Sınırlar

Ekran kartları ve Qwen2 dışındaki model aileleri 0.4.0 sürümünü gerektirir. Bu sürüm henüz yayımlanmadı, ancak bu depodan derleyebilirsiniz. 3B'den büyük hiçbir model denenmedi. Parola veya kullanım sınırı yoktur, bu yüzden internete açmadan önce önüne bir vekil sunucu koyun.

## Lisans

[MIT](../../LICENSE)

<sub>Bu bir çeviridir. Farklılık olursa İngilizce sürüm geçerlidir.</sub>
