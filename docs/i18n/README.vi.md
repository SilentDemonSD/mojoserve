<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>Chạy mô hình ngôn ngữ nhanh trên CPU thông thường hoặc card đồ họa NVIDIA.</b><br>Một chương trình nhỏ duy nhất, có sẵn API theo kiểu OpenAI và trang trò chuyện. Không cần cài thêm gì khác.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <a href="README.ar.md">العربية</a> · <a href="README.tr.md">Türkçe</a> · <b>Tiếng&nbsp;Việt</b> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 người dùng cùng lúc: nhanh gấp 2,5 lần llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="1 người dùng: nhanh gấp 1,8 lần llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="Từ đầu tiên với câu hỏi dài: chờ bằng một nửa llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="Bộ nhớ với 8 người dùng: ít hơn llama.cpp 44%" width="49%"></picture>
</p>

<p align="center"><sub>Qwen2.5-0.5B, 4 bit, trên một nhân CPU, so với llama.cpp ở chế độ ít bộ nhớ. <a href="../performance.md">Cách đo</a></sub></p>

- **Càng đông càng nhanh.** Các yêu cầu được tính chung trong từng bước, nên tổng tốc độ tăng khi có thêm người dùng.
- **Nhỏ gọn.** Dùng 402 MB bộ nhớ khi trả lời 8 người dùng. Cả chương trình là một tệp 2 MB.
- **Chạy cả trên card đồ họa.** Với `--gpu`, 8 người dùng đạt tốc độ gấp 2,1 lần llama.cpp dùng CUDA. Cần phiên bản 0.4.0 trở lên.
- **Quen thuộc.** Theo API trò chuyện của OpenAI, gồm cả truyền từng phần.
- **Dùng được ngay.** Có sẵn trò chuyện trên web và trong terminal.

| Số token mỗi giây trên RTX 4060 Laptop, theo số người dùng | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

## Mô hình là văn bản, không phải mã

Hầu hết máy chủ cần mã chương trình mới cho mỗi họ mô hình. MojoServe chỉ biết các bước toán đơn giản. Một văn bản ngắn, gọi là công thức, cho biết mô hình dùng những bước nào và theo thứ tự nào.

1. **Đọc tệp mô hình.** Tên và kích thước các bảng cho thấy phần lớn thiết kế.
2. **Thử những gì tệp không nói.** Thử từng lựa chọn trên một đoạn văn ngắn và giữ lựa chọn dự đoán tốt nhất.
3. **Lưu công thức.** Cùng một công thức chạy được trên bộ xử lý và trên card đồ họa.

Từ Qwen2 đến Qwen3 chỉ cần hai dòng:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

Nhờ vậy, một họ mới có thể chạy mà không phải chờ chúng tôi, và mỗi bước được tăng tốc đều giúp mọi mô hình dùng bước đó. Chỉ một kiểu tính toán mới mới cần mã mới. [Cách một mô hình mới chạy được](../new-models.md)

Số token mỗi giây trên Jetson Orin Nano Super với `--gpu`:

| Mô hình | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | Nhanh hơn, 8 👤 |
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

## Bắt đầu nhanh

Bạn cần một máy tính 64 bit chạy Linux, Windows hoặc macOS với bộ xử lý Intel, AMD hoặc ARM, và một mô hình ở định dạng GGUF. Các lệnh dưới đây dành cho Linux và macOS và tải về một mô hình nhỏ. [Windows và các cách cài đặt khác](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

Mở http://127.0.0.1:8000 để trò chuyện, hoặc đặt câu hỏi từ terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Kể tên ba loại trái cây."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="Trang trò chuyện của MojoServe" width="80%"></picture>
</p>

## Tài liệu

- [Cài đặt](../install.md): tải về, Docker, biên dịch, tùy chọn
- [Chuyển đổi](../migration/README.md): từ llama.cpp, Ollama, vLLM, Python hoặc API trực tuyến
- [API](../api.md): địa chỉ, các trường, lỗi
- [Hiệu năng](../performance.md): kết quả đầy đủ, độ chính xác, phương pháp
- [Cách hoạt động](../how-it-works.md): vì sao nhanh và nhỏ
- [Mô hình mới](../new-models.md): cách chạy một mô hình MojoServe chưa từng thấy
- [Phát triển](../development.md): kiểm thử, công cụ kiểm tra, cấu trúc
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## Giới hạn

Card đồ họa và các họ mô hình ngoài Qwen2 cần phiên bản 0.4.0. Phiên bản này chưa phát hành, nhưng bạn có thể tự biên dịch từ kho mã này. Chưa thử nghiệm mô hình nào lớn hơn 3B. Không có mật khẩu hay giới hạn sử dụng, vì vậy hãy đặt một proxy phía trước trước khi mở ra internet.

## Giấy phép

[MIT](../../LICENSE)

<sub>Đây là bản dịch. Nếu có khác biệt, bản tiếng Anh được ưu tiên.</sub>
