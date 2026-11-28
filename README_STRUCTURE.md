# 🏛️ CARE-RAG Clean Architecture & Project Structure Guide
> **الريدمي الثالثة: دليل هيكل المشروع وتصميم الـ Clean Architecture**  
> توضح هذه الوثيقة كل مجلد وملف تم بناؤه في المشروع، مع شرح مبسط لدوره ومسؤولياته وفق قواعد **Clean Architecture (Inward Dependency Rule)**.
>
> * **المرجع النظري والسيرفاي:** [`README.md`](./README.md)  
> * **خطة التنفيذ والأبحاث الثلاثة:** [`README_IMPLEMENTATION.md`](./README_IMPLEMENTATION.md)  
> * **نوتبوك التشغيل التفاعلي:** [`care_rag_experiments.ipynb`](./care_rag_experiments.ipynb)

---

## 🧭 1. قاعدة التبعية الذهبية (The Dependency Rule)

```text
       ┌───────────────────────────────────────────────────────────┐
       │   4. Presentation / Notebook (care_rag_experiments.ipynb) │
       │      & Facade / DI Container (care_rag/presentation/)     │
       │  ┌─────────────────────────────────────────────────────┐  │
       │  │  3. Infrastructure    (care_rag/infrastructure/)    │  │
       │  │  ┌───────────────────────────────────────────────┐  │  │
       │  │  │  2. Application    (care_rag/application/)     │  │  │
       │  │  │  ┌─────────────────────────────────────────┐  │  │  │
       │  │  │  │  1. Domain      (care_rag/domain/)      │  │  │  │
       │  │  │  │     Pure Python (Zero ML/DB Imports)    │  │  │  │
       │  │  │  └─────────────────────────────────────────┘  │  │  │
       │  │  └───────────────────────────────────────────────┘  │  │
       │  └─────────────────────────────────────────────────────┘  │
       └───────────────────────────────────────────────────────────┘
```

* **القاعدة:** الاعتمادية تتجه **للداخل فقط**؛ أي أن طبقة الـ `Domain` لا تستورد `torch` أو `transformers` أو `faiss` أبداً، وطبقة الـ `Application` تتعامل فقط مع واجهات مجردة (`Ports`)، بينما تقوم طبقة الـ `Infrastructure` بربط الموديلات المحلية الفعلية (`Qwen2.5-3B-4bit`, `BGE-Small`, `BART-Large-MNLI`) بتلك الواجهات، وتتولى طبقة الـ `Presentation` + `Jupyter Notebook` عرض النتائج والجداول والرسومات تفاعلياً.

---

## 📂 2. شجرة ملفات المشروع الحالية (Current Directory Tree)

```text
adaptive-rag-survey/
├── .gitignore                                 # استبعاد الكاش والبيانات الضخمة ونقاط التوقف الوسيطة
├── README.md                                  # السيرفاي الأكاديمي الشامل، المعادلات، والكتالوج
├── README_IMPLEMENTATION.md                   # تحليل الفجوات لأقوى 3 أوراق + تصميم Paper 4 والخطة
├── README_STRUCTURE.md                        # [أنت هنا] شرح مبسط لهيكل المشروع وكل إضافة جديدة
├── care_rag_experiments.ipynb                 # نوتبوك Jupyter التفاعلي لتشغيل التجارب والرسوم البيانية
├── pytest.ini                                 # إعدادات تشغيل اختبارات Pytest
│
├── paper/                                     # الورقة البحثية النهائية الجاهزة للنشر ومرفقاتها
│   ├── main.tex                               # المخطوط الكامل بصيغة LaTeX (ACL/CSUR) جاهز لـ Overleaf
│   ├── SURVEY_PAPER.md                        # النسخة المقروءة الكاملة بالماركداون مع الجداول والرسومات
│   ├── references.bib                         # قاعدة المراجع المتحقَّق منها (32 مرجعاً)
│   └── figures/                               # جميع المخططات والرسومات عالية الدقة للورقة
│
├── care_rag/                                  # الحزمة البرمجية الرئيسية بنظام Clean Architecture
│   ├── __init__.py
│   │
│   ├── domain/                                # [الطبقة 1] بايثون نقي 100% — القوانين والكيانات
│   │   ├── __init__.py
│   │   ├── exceptions.py                      # أخطاء المجال المخصصة (التحقق والمعايرة)
│   │   ├── models.py                          # الكيانات: QuerySample, RouteClass, PipelineOutcome
│   │   └── rules.py                           # المعادلات: Entropy, RRF, Conformal, F1, AURC, Wilson CI & Bootstrap p-values
│   │
│   ├── application/                           # [الطبقة 2] تنسيق المنطق وسير العمل بدون مكتبات خارجية
│   │   ├── __init__.py
│   │   ├── dto.py                             # كائنات نقل البيانات وجدول سياسات الأنظمة الـ 9 + 5 استئصالات
│   │   ├── ports.py                           # الواجهات المجردة (Generator, Retriever, Verifier, Repo)
│   │   └── use_cases.py                       # حالات الاستخدام: التوجيه الآمن، الاسترجاع المبكر، المعايرة، التقييم
│   │
│   ├── infrastructure/                        # [الطبقة 3] المحولات الفعلية للموديلات والبيانات
│   │   ├── __init__.py
│   │   ├── llm_adapter.py                     # محول Qwen2.5-3B-4bit لاستخراج Logits والتوجيه وتوليد الإجابات
│   │   ├── retriever_adapter.py               # محول البحث الهجين (FAISS + BGE-Small CPU + BM25 + RRF)
│   │   ├── nli_adapter.py                     # محول BART-Large-MNLI بـ Sentence-Bridge وتفريغ VRAM ديناميكياً (CUDA Offload)
│   │   ├── dataset_adapter.py                 # محول PopQA و HotpotQA (GRAB) و RGB مع فصل شرائح المعايرة والاختبار
│   │   └── reporting_adapter.py               # محول DataFrames، جداول LaTeX، ورسوم Pareto & Risk-Coverage
│   │
│   └── presentation/                          # [الطبقة 4] واجهة النوتبوك وحقن الاعتماديات
│       ├── __init__.py
│       ├── container.py                       # Dependency Injection كسول مع تحرير NLI أثناء النماذج الأولية لحفظ VRAM/RAM
│       └── notebook_facade.py                 # واجهة النوتبوك مع حفظ استئناف لكل نموذج (Checkpoint/Resume) وتوليد الرسومات
│
└── tests/                                     # الاختبارات الآلية المعزولة
    ├── __init__.py
    └── unit/
        ├── __init__.py
        ├── test_domain_rules.py               # اختبارات المعادلات الرياضية والكيانات (<0.1s)
        ├── test_use_cases.py                  # اختبارات سيناريوهات التوجيه والامتناع بـ Mocks
        └── test_notebook_facade.py            # اختبارات واجهة النوتبوك وحفظ المخرجات والرسومات

# المجلدات التوليدية التلقائية (تُنشأ عند التشغيل):
# ├── .data_cache/                             # الكاش المحلي لملفات RGB JSON
# └── results/                                 # مخرجات التجارب (summaries.csv/json, table_results.tex, pareto_trilemma.png)
```

---

## 🧩 3. شرح مبسط لكل طبقة وملف (Layer-by-Layer Explanation)

### 🔹 الطبقة الأولى: `care_rag/domain/` (قلب المنطق الرياضي)
هذه الطبقة معزولة تماماً عن أي مكتبة ذكاء اصطناعي، وتُختبر في أجزاء من الثانية:
* **`exceptions.py`:** يُعرّف الأخطاء الخاصة بمجال البحث مثل فشل المعايرة (`CalibrationError`) أو إدخال بيانات غير صالحة (`DomainValidationError`).
* **`models.py`:** يحتوي على الكيانات الأساسية في البحث:
  * `RouteClass`: يحدد مسار السؤال ($C_0$ مباشر، $C_1$ خطوة واحدة، $C_2$ متعدد الخطوات).
  * `AbstentionReason`: سبب القرار (دليل موثق، عدم كفاية الدليل، تناقض/تضليل، أو فشل التحسن التكراري).
  * `SystemVariant`: قائمة موحدة تضم الـ 8 نماذج المرجعية (`Direct`, `Naive`, `Prompt-Abstain`, `Adaptive-RAG`, `TARG`, `FLARE-Lite`, `CRAG-Lite`, `SABER-Lite`) + نظامنا `CARE_RAG` + الـ 5 اختبارات استئصالية (Ablations).
  * `ConformalThresholds`, `StageLatencies`, `TokenBreakdown`, `PipelineOutcome`: لتسجيل كل تفاصيل الزمن والتوكنز ودرجات التحقق.
* **`rules.py`:** يضم القوانين الرياضية النقية:
  * حساب `Shannon Entropy`، بوابة عدم اليقين (`TARG`)، وحارس `requires_external_lookup` لمنع تخطي الاسترجاع في الأسئلة المقارنة/الزمنية الحديثة.
  * دمج الترتيب `Reciprocal Rank Fusion (RRF)`.
  * معادلة المعايرة الإحصائية `Split-Conformal Quantile` وحساب عتبتي $(\hat{\tau}_{\text{entail}}, \hat{\tau}_{\text{contra}})$.
  * سياسة الامتناع ثلاثية الحماية (`evaluate_abstention_policy`) التي تمنع الانهيار التكراري (*DeclineCraft*) وتصد التضليل (*GRAB-RAG*).
  * دوال التقييم (`EM`, `Token F1`, `AURC`).

### 🔹 الطبقة الثانية: `care_rag/application/` (تنسيق حالات الاستخدام)
* **`ports.py`:** يحدد العقود المجردة (Interfaces) التي تحتاجها المنظومة دون معرفة تفاصيل التنفيذ (`GeneratorPort`, `RetrieverPort`, `NLIVerifierPort`, `DatasetRepositoryPort`, `MetricsSinkPort`).
* **`dto.py`:** يحتوي على جدول السياسات الموحد **`VARIANT_POLICIES`**؛ بدلاً من كتابة 14 مساراً مكرراً، يتم توصيف كل نموذج مرجعي أو اختبار استئصالي بمجموعة أعلام واضحة.
* **`use_cases.py`:** يحتوي على 4 حالات استخدام رئيسية:
  1. `RouteQueryUseCase`: يحسب عدم اليقين الأولي ويقرر المسار ($C_0/C_1/C_2$).
  2. `ExecuteRagPipelineUseCase`: يدير رحلة السؤال كاملة لأي نظام عبر جدول السياسات (بما فيها `FLARE-Lite` وتوليد مسودة PK لـ `SABER-Lite`) ويسجل الزمن والتوكنز بدقة في كل مرحلة.
  3. `CalibrateConformalUseCase`: يعاير عتبات الأمان على بيانات التحقق.
  4. `EvaluateTrilemmaUseCase`: يجمع النتائج ويحسب مقاييس الجودة والسلامة والكفاءة.

### 🔹 الطبقة الثالثة: `care_rag/infrastructure/` (الربط مع PyTorch و HuggingFace)
* **`llm_adapter.py`:** يغلف نموذج `unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit` (المخزن محلياً بـ 4-bit) لتوليد المسودة واستخراج الـ `logits` مباشرة وحساب الـ Entropy والـ Margin والتوكنز بدقة.
* **`retriever_adapter.py`:** يبني فهرس بحث هجين يجمع بين البحث الدلالي (`BAAI/bge-small-en-v1.5` + `FAISS`) والبحث المعجمي (`BM25`).
* **`nli_adapter.py`:** يغلف نموذج `facebook/bart-large-mnli` (أو `nli-deberta-v3-small`) مع قراءة `id2label` ديناميكياً لتجنب خطأ ترتيب التصنيفات (`contradiction`, `neutral`, `entailment`).
* **`dataset_adapter.py`:** يحمّل ويهيئ `PopQA` (Head vs. Tail)، ومجموعات `HotpotQA` الرباعية وفق بروتوكول `GRAB-RAG`، وملفات `RGB` (`en_fact.json`).
* **`reporting_adapter.py`:** يحول النتائج إلى `Pandas DataFrame` لعرضها داخل النوتبوك، ويحفظ `JSON` و`CSV`، ويولّد جدول المقارنة بصيغة **`LaTeX`**، ويرسم 3 مخططات بيانية للورقة (`Pareto Frontier`, `Risk-Coverage Curves`, `GRAB 4-Condition Breakdown`).

### 🔹 الطبقة الرابعة: `care_rag/presentation/` و النوتبوك `care_rag_experiments.ipynb`
* **`container.py`:** نقطة التجميع (Dependency Injection) بتحميل كسول (Lazy Loading) للموديلات الثقيلة.
* **`notebook_facade.py`:** واجهة نظيفة (`NotebookExperimentFacade`) تستدعيها خلايا النوتبوك لتبسيط الكود وإظهار شريط التقدم (`tqdm`) وجداول Pandas ورسومات Matplotlib مباشرة.
* **`care_rag_experiments.ipynb`:** النوتبوك التفاعلي الرئيسي الذي يُغني تماماً عن أوامر الـ CLI، ومربوط مباشرة ببيئة **`unsloth_env`**.
* **`tests/unit/`:** اختبارات معزولة بالذاكرة (14 اختباراً تشمل قواعد النطاق وواجهة النوتبوك و`SABER-Lite` و`FLARE-Lite`) لضمان سلامة القوانين والمنطق.

---

## 📓 4. طريقة التشغيل عبر النوتبوك (بدون أوامر CLI)

1. افتح الملف **[`care_rag_experiments.ipynb`](./care_rag_experiments.ipynb)** داخل محرر الأكواد (VS Code / Antigravity / Jupyter).
2. تأكد من اختيار الـ Kernel باسم **`unsloth_env`** من أعلى يمين النوتبوك.
3. شغّل الخلايا بالترتيب (من القسم **1️⃣** إلى القسم **8️⃣**):
   * الخلايا **1–3**: تفحص كارت الشاشة، تشغّل اختبارات الوحدات، وتحمّل الداتا سيت مع جدول معاينة تفاعلي.
   * الخلية **4**: تجري المعايرة الإحصائية (Conformal Calibration) وتحفظ العتبات تلقائياً.
   * الخليتان **5–6**: تشغّلان المقارنة الكاملة للأنظمة الـ 9 ثم التجارب الاستئصالية الـ 5 وتعرضان الجداول داخل النوتبوك.
   * الخلية **7**: ترسم منحنيات `Pareto` و `Risk-Coverage` و `GRAB 4-Condition` مباشرة داخل النوتبوك وتطبع كود **LaTeX** جاهزاً للنسخ.
   * الخلية **8**: مختبر تفاعلي لفحص أي سؤال فردي ومراقبة قرار النموذج خطوة بخطوة.
