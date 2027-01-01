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

## النماذج نص وليست شيفرة

تحتاج معظم الخوادم إلى شيفرة برمجية جديدة لكل عائلة من النماذج. أما MojoServe فلا يعرف سوى خطوات حسابية بسيطة. ويحدد نص قصير، هو الوصفة، الخطوات التي يستخدمها النموذج وترتيبها.

1. **يقرأ ملف النموذج.** تكشف أسماء الجداول وأحجامها معظم التصميم.
2. **يختبر ما لا يذكره الملف.** يجرّب كل خيار على نص قصير ويحتفظ بالخيار الأفضل توقعًا.
3. **يحفظ الوصفة.** تعمل الوصفة نفسها على المعالج وعلى بطاقة الرسومات.

الانتقال من Qwen2 إلى Qwen3 سطران فقط:

```diff
   q = multiply x attn_q
   k = multiply x attn_k
   v = multiply x attn_v
+  q = norm q attn_q_norm
+  k = norm k attn_k_norm
   q = rotate q
```

لذلك يمكن لعائلة جديدة أن تعمل دون انتظارنا، وكل خطوة نسرّعها تفيد جميع النماذج التي تستخدمها. ولا يحتاج إلى شيفرة جديدة إلا نوع جديد من الحساب. [كيف يبدأ نموذج جديد بالعمل](../new-models.md)

عدد الرموز في الثانية على Jetson Orin Nano Super مع `--gpu`:

| النموذج | MojoServe, 1 👤 | llama.cpp, 1 👤 | MojoServe, 8 👤 | llama.cpp, 8 👤 | أسرع, 8 👤 |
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

## البدء السريع

تحتاج إلى جهاز 64 بت يعمل بنظام Linux أو Windows أو macOS بمعالج Intel أو AMD أو ARM، ونموذج بصيغة GGUF. الأوامر التالية مخصصة لنظامي Linux وmacOS وتنزّل نموذجًا صغيرًا. [ويندوز وطرق التثبيت الأخرى](../install.md)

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
- [نماذج جديدة](../new-models.md): كيف يعمل نموذج لم يره MojoServe من قبل
- [التطوير](../development.md): الاختبارات والفحوص وبنية المشروع
- [AGENTS.md](../../AGENTS.md), [llms.txt](../../llms.txt)

## الحدود

تتطلب بطاقات الرسومات وعائلات النماذج الأخرى غير Qwen2 الإصدار 0.4.0. لم يصدر بعد، لكن يمكنك بناؤه من هذا المستودع. لم يُختبر أي نموذج أكبر من 3B. لا توجد كلمة مرور ولا حد للاستخدام، لذا ضع خادمًا وكيلًا أمامه قبل إتاحته على الإنترنت.

## الرخصة

[MIT](../../LICENSE)

<sub>هذه ترجمة. عند وجود اختلاف تُعتمد النسخة الإنجليزية.</sub>

</div>
