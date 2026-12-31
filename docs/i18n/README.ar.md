<div dir="rtl">

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/banner-dark.svg"><img src="../assets/banner-light.svg" alt="MojoServe" width="100%"></picture>
</p>

<p align="center"><b>تشغيل سريع لنماذج اللغة على معالج عادي أو بطاقة رسومات NVIDIA.</b><br>برنامج واحد صغير يضم واجهة برمجية بأسلوب OpenAI ومحادثة على الويب. لا حاجة إلى تثبيت أي شيء آخر.</p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-1A1A1A?style=flat-square" alt="MIT"> <img src="https://img.shields.io/badge/Mojo-1.3-FF552A?style=flat-square" alt="Mojo 1.3"> <img src="https://img.shields.io/badge/size-2_MB-1A1A1A?style=flat-square" alt="2 MB"> <img src="https://img.shields.io/badge/API-OpenAI--style-1A1A1A?style=flat-square" alt="OpenAI-style API"></p>

<p align="center"><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <b>العربية</b> · <a href="README.tr.md">Türkçe</a> · <a href="README.vi.md">Tiếng&nbsp;Việt</a> · <a href="README.id.md">Bahasa&nbsp;Indonesia</a></p>

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-eight-users-dark.svg"><img src="../assets/card-eight-users-light.svg" alt="8 مستخدمين معًا: 2.5 ضعف سرعة llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-one-user-dark.svg"><img src="../assets/card-one-user-light.svg" alt="مستخدم واحد: 1.8 ضعف سرعة llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-first-word-dark.svg"><img src="../assets/card-first-word-light.svg" alt="الكلمة الأولى لنص طويل: نصف وقت الانتظار في llama.cpp" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/card-memory-dark.svg"><img src="../assets/card-memory-light.svg" alt="الذاكرة مع 8 مستخدمين: أقل بنسبة 44% من llama.cpp" width="49%"></picture>
</p>

<p align="center"><sub>نموذج Qwen2.5-0.5B بدقة 4 بت على نواة معالج واحدة، مقارنةً مع llama.cpp في وضع الذاكرة المنخفضة. <a href="../performance.md">طريقة القياس</a></sub></p>

- **أسرع معًا.** تُحسب الطلبات في خطوات مشتركة، فتزداد السرعة الإجمالية مع زيادة المستخدمين.
- **صغير.** 402 ميغابايت من الذاكرة أثناء الرد على 8 مستخدمين. البرنامج ملف واحد حجمه 2 ميغابايت.
- **يعمل على بطاقة الرسومات أيضًا.** مع `--gpu` يحصل 8 مستخدمين على 2.1 ضعف سرعة llama.cpp مع CUDA. يتطلب الإصدار 0.4.0 أو أحدث.
- **مألوف.** يتبع واجهة المحادثة من OpenAI، بما فيها البث المباشر للرد.
- **جاهز للاستخدام.** يتضمن محادثة على الويب ومحادثة في الطرفية.

| عدد الرموز في الثانية على RTX 4060 Laptop حسب عدد المستخدمين | 1 | 4 | 8 |
|---|---|---|---|
| **MojoServe `--gpu`** | **404** | **1179** | **1643** |
| llama.cpp, CUDA | 375 | 871 | 771 |

| عدد الرموز في الثانية على Jetson Orin Nano Super حسب عدد المستخدمين | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **MojoServe `--gpu`** | **94** | **242** | **713** | **1112** |
| llama.cpp, CUDA | 68 | 164 | 220 | 497 |

## البدء السريع

تحتاج إلى جهاز 64 بت يعمل بنظام Linux أو Windows أو macOS بمعالج Intel أو AMD أو ARM، ونموذج Qwen2 أو Qwen2.5 بصيغة GGUF. الأوامر التالية مخصصة لنظامي Linux وmacOS وتنزّل نموذجًا صغيرًا. [ويندوز وطرق التثبيت الأخرى](../install.md)

```bash
curl -fsSL https://mojoserve.mysterysd.in/install.sh | bash
curl -L -o model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
mojoserve serve model.gguf --web
```

افتح http://127.0.0.1:8000 للمحادثة، أو اطرح سؤالًا من الطرفية:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "اذكر ثلاث فواكه."}], "stream": true}'
```

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="../assets/chat-dark.png"><img src="../assets/chat-light.png" alt="محادثة الويب في MojoServe" width="80%"></picture>
</p>

## التوثيق

- [التثبيت](../install.md): التنزيل وDocker والبناء والخيارات
- [الانتقال](../migration/README.md): من llama.cpp أو Ollama أو vLLM أو Python أو واجهات الإنترنت
- [الواجهة البرمجية](../api.md): العناوين وحقول الطلب والأخطاء
- [الأداء](../performance.md): النتائج الكاملة والدقة والطريقة
- [كيف يعمل](../how-it-works.md): ما الذي يجعله سريعًا وصغيرًا
- [التطوير](../development.md): الاختبارات والفحوص وبنية المشروع
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## الحدود

يشغّل MojoServe نماذج من نوع Qwen2 فقط، على المعالج أو على بطاقة رسومات NVIDIA واحدة، ولم يُختبر سوى نموذج 0.5B. لا توجد كلمة مرور ولا حد للاستخدام، لذا ضع خادمًا وكيلًا أمامه قبل إتاحته على الإنترنت.

## الرخصة

[MIT](../../LICENSE)

<sub>هذه ترجمة. عند وجود اختلاف تُعتمد النسخة الإنجليزية.</sub>

</div>
