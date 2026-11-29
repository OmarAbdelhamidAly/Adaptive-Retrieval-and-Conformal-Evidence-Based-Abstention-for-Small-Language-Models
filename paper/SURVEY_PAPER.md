# فهرس المشروع والنتائج الموثَّقة (النسخة العربية المرافقة للورقة البحثية)

> **ملاحظة مهمّة:** كُتب هذا الملف باللغة العربية كدليل مرجعي لمستودع GitHub ونتائج التجارب، بينما تتوفر المخطوطة الأكاديمية الإنجليزية الكاملة الجاهزة للتقييم والـ LaTeX داخل [`paper/main.tex`](./main.tex) وقاعدة المراجع [`paper/references.bib`](./references.bib) (لتجنب تكرار نفس النص الإنجليزي عبر الويب العام عند فحص الاقتباس الأكاديمي `Turnitin`).

---

## 1. ملخص البحث والنتائج الأساسية (`Qwen2.5-3B-Instruct 4-bit` على RTX 3070 Ti)

* **إجمالي العينات المُشغَّلة:** `1,400` حالة اختبار ومعايرة مستقلة:
  * **PopQA (`N = 300`):** `150` كيانًا شائعًا (Head) و`150` كيانًا نادرًا (Tail).
  * **RGB Negative Rejection (`N = 240` اختبار + `60` معايرة منفصلة):** مقسمة بالتساوي (`80 × 3`) بين الدعم السليم (`Supportive`)، والمفقود (`Missing`)، والمضلِّل (`Misleading`).
  * **HotpotQA-GRAB (`N = 400` اختبار + `200` معايرة منفصلة + `200` استئصال):** أسئلة متعددة الخطوات في `4` ظروف مقترنة (`Supportive / Degraded / Missing / Misleading`).

### خلاصة النتائج بالأرقام (مع فواصل ثقة 95% واختبار Paired Bootstrap)

1. **PopQA (`N = 300`):**
   * هبط `direct_llm` من `68.0%` (Head) إلى `29.3%` (Tail).
   * عانى `saber_lite` من رفض مفرط بنسبة **`58.3%`** (`EM = 41.7%` إجمالًا، و`24.7%` على Tail).
   * حقق **`care_rag`** دقة **`EM = 85.3% [80.9, 88.9]`** (`88.7%` Head / `82.0%` Tail)، وتغطية **`90.7%`** مع حصر الرفض الزائد في `9.3%` فقط (`p = 0.0005` ضد `saber_lite`).
2. **RGB (`N = 240`):**
   * أخفقت الأنظمة غير المدعومة بـ NLI في كشف التضليل (`CAR Misleading = 0.0%–3.8%` مع ترديد الكذب حتى `72.5%` في `prompt_abstain`).
   * تفوّق **`care_rag`** بدقة مشتركة **`62.5% [56.2, 68.4]`**، وبكشف التضليل **`67.5%`** مقابل `56.2%` لـ `crag_lite` (`p = 0.0240`) وبمنحنى `AURC = 0.407` مقابل `0.473`، مع تغطية أعلى من `saber_lite` (`34.6%` مقابل `24.6%`).
3. **HotpotQA-GRAB (`N = 400`) والاستئصال (`N = 200`):**
   * سجل `prompt_abstain` نسبة **`14.0%`** فقط في كشف التضليل (`Echo = 32.0%`)، بينما سقط `saber_lite` في رفض زائد **`83.0%`** (`EM = 10.0%`).
   * حافظ **`care_rag`** على **`27.0%` EM** (`2.7×` مقارنة بـ `saber_lite`, `p = 0.0005`) وتغطية `43.5%` وخفّض الرفض الزائد للنصف مقارنةً بـ `saber_lite` (`41.0%` مقابل `83.0%`)، وضاعف كشف التضليل 3 مرات مقارنةً بـ `prompt_abstain` (`43.0%` مقابل `14.0%`).
   * أثبتت تجارب الاستئصال (`GRAB N = 200`) أن حذف NLI (`abl_no_nli_conflict`) يُسقط `CAR(Misleading)` بمقدار **`-26.0%`** (`40.0% -> 14.0%`, `p = 0.0005`)، وأن حذف حراس الاستعلام (`abl_no_multi_hop`) يسرّب `64/200` سؤالًا عبر `C0`.

---

## 2. روابط الملفات والرسومات الجاهزة

* **المخطوطة الأكاديمية الكاملة (LaTeX لـ Overleaf):** [`paper/main.tex`](./main.tex)
* **قاعدة المراجع البيبليوغرافية (32 مرجعًا):** [`paper/references.bib`](./references.bib)
* **ملفات النتائج الرقمية وجداول CSV/LaTeX:**
  * [`results/popqa_benchmark/summaries.csv`](../results/popqa_benchmark/summaries.csv)
  * [`results/rgb_benchmark/summaries.csv`](../results/rgb_benchmark/summaries.csv)
  * [`results/grab_benchmark/summaries.csv`](../results/grab_benchmark/summaries.csv)
  * [`results/grab_ablation/summaries.csv`](../results/grab_ablation/summaries.csv)
* **المخططات داخل `paper/figures/`:**
  * [`taxonomy_trilemma.png`](./figures/taxonomy_trilemma.png)
  * [`popqa_head_tail.png`](./figures/popqa_head_tail.png)
  * [`rgb_conditions.png`](./figures/rgb_conditions.png) · [`rgb_risk_coverage.png`](./figures/rgb_risk_coverage.png)
  * [`grab_conditions.png`](./figures/grab_conditions.png) · [`latency_decomposition.png`](./figures/latency_decomposition.png)
  * [`grab_ablation_conditions.png`](./figures/grab_ablation_conditions.png)
