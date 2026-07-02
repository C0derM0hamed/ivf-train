# ملخص مراحل مشروع IVF/ICSI — بالعربية

> ملخص تفصيلي لكل مرحلة من الـ 14 مرحلة في دليل المشروع، مع التقنيات المستخدمة وأهم أسئلة المناقشة.

---

# المرحلة 1 — فهم المشكلة (Problem Understanding)

## الفكرة الأساسية

نستخدم **التعلم الآلي** (`Machine Learning`) لأن نجاح أطفال الأنابيب يعتمد على عشرات المتغيرات البيولوجية المتفاعلة (العمر، AMH، جودة الأجنة…) بعلاقات **غير خطية ومعقدة** لا يستطيع الطبيب كتابة قواعد ثابتة لها. المشكلة هي **تصنيف ثنائي** (`Binary Classification`): هل ستنجح الدورة أم لا؟ النموذج يُخرج **احتمالًا** للنجاح، والقرار النهائي للطبيب — النموذج **دعم قرار** (`Decision Support`) وليس بديلًا عنه.

## ما المستخدم في هذه المرحلة؟

| المفهوم | الاستخدام في المشروع |
|---|---|
| `Supervised Learning` | التعلم من سجلات مرضى لها نتيجة معروفة (حمل/لا) |
| `Binary Classification` | الهدف: نجاح (1) أو فشل (0) |
| `Mitchell's T/E/P` | T = التنبؤ بالنجاح، E = السجلات التاريخية، P = ROC-AUC |
| `Probability vs. Label` | النموذج يُخرج احتمالًا؛ القرار يأتي بعتبة (`Threshold`) |
| `Decision Support` | مساعدة العيادة والمريض — لا يقرر وحده |

## أهم المصطلحات

- `Supervised Learning` — تعلم إشرافي: كل مثال له إجابة صحيحة
- `Binary Classification` — تصنيف ثنائي: فئتان فقط
- `Non-linear relationships` — علاقات غير خطية بين المتغيرات
- `Decision support (not autonomy)` — دعم القرار وليس استقلالية

## أهم أسئلة الدكتورة

**س1: لماذا ML وليس قاعدة سريرية بسيطة؟**
> القواعد الثابتة (مثل قطع العمر) تلتقط تأثيرات من الدرجة الأولى فقط. نجاح IVF ينتج من تفاعلات غير خطية (عمر × AMH × عدد الأجنة). ML يتعلم هذه التفاعلات ويُخرج احتمالًا فرديًا.

**س2: هل هذا Supervised أم Unsupervised؟**
> Supervised — كل سجل له تسمية معروفة (حمل نعم/لا). Unsupervised بدون تسميات يجيب سؤالًا مختلفًا (مثل اكتشاف أنواع المرضى).

**س3: هل يمكن إعادة صياغته كـ Regression؟**
> فقط بشكل مصطنع (مثل عدد أكياس الحمل) — لكن القرار السريري ثنائي (المتابعة/التوجيه)، لذا التصنيف الثنائي مع احتمال هو الإطار الصحيح.

**س4: لماذا ليس Regression رغم أن النموذج يُخرج احتمالًا؟**
> الاحتمال قيمة مستمرة لكنها **ثقة معايرة** (`Calibrated Confidence`) للفئة الإيجابية. التسمية الأساسية فئوية (نجاح/فشل)، والتقييم بمقاييس تصنيف.

### Cheat Sheet — المرحلة 1

- ML لأن العلاقات معقدة وغير خطية
- Binary Classification — ليس Regression
- Probability ≠ Regression
- Decision Support — الطبيب يقرر
- هدفان: كفاءة العيادة + توجيه المريض

---

# المرحلة 2 — فهم البيانات (Data Understanding)

## الفikرة الأساسية

قبل أي نمذجة، يجب فهم **معنى كل عمود** ونوعه ووحداته ونطاقه الصحيح. في البيانات الطبية الأسماء غامضة والترميز غير متسق والفراغ قد يعني أشياء مختلفة. **Garbage in, garbage out** — النموذج لا يتجاوز جودة بياناته.

## ما المستخدم في هذه المرحلة؟

| المفهوم | التعريف | مثال IVF |
|---|---|---|
| `Dataset` | مجموعة السجلات الكاملة | 927 مريض × 27 عمود |
| `Record / Instance` | صف واحد = دورة واحدة | مريض واحد |
| `Feature / Predictor` | عمود مدخل | عمر الزوجة، AMH، BMI |
| `Target / Label` | ما نتنبأ به | الحمل السريري (1/0) |
| `Numerical` | أرقام | AMH، BMI، العمر |
| `Continuous` | أي قيمة في نطاق | AMH = 2.31 |
| `Discrete` | أعداد صحيحة | عدد الأجنة المنقولة |
| `Categorical` | فئات بدون ترتيب عددي | جودة AFC (poor/average/good) |
| `Binary` | فئتان فقط | Fresh/Frozen، نجاح/فشل |

## ما يفحصه مهندس ML قبل أي شيء

- الشكل: عدد الصفوف والأعمدة — هل العينة كافية؟
- أنواع البيانات: هل عمود رقمي مخزّن كنص؟
- القيم المفقودة: أي أعمدة فيها فراغات و**ماذا يعني الفراغ**؟
- التكرارات: هل مريض مسجّل مرتين؟
- تعريف الهدف: أي عمود يمثل النتيجة؟
- المعقولية: قيم مستحيلة (BMI = 2، عمر = 2)؟
- خطر التسريب: أي أعمدة تُعرف **بعد** النتيجة؟

## أهم أسئلة الدكتورة

**س1: كيف عرفت أي أعمدة Features وأيها Outcomes؟**
> بالتفكير في **الزمن**: الميزة يجب أن تكون معروفة قبل نقطة التنبؤ (نقل الجنين/اختبار الحمل). الديموغرافيا وAMH وعدد الأجنة = قبل النتيجة. الحمل والإجهاض والولادة = بعد النتيجة = تسريب.

**س2: لماذا يهم التمييز بين Continuous و Discrete؟**
> يؤثر على المعالجة — المتغيرات المستمرة قد تحتاج Scaling؛ العددية المنفصلة تُترك كما هي؛ الفئوية تحتاج Encoding. تصنيف عدّ كمستمر يحقن ترتيبًا زائفًا.

**س3: البيانات من مركز واحد وصغيرة — هل كافية؟**
> كافية لـ proof-of-concept ومشروع تخرج، لكنها تحد من التعميم. نعترف بذلك في قيود المشروع ونوصي بتحقق خارجي متعدد المراكز.

### Cheat Sheet — المرحلة 2

- Record = مريض/دورة | Feature = مدخل | Target = مخرج
- Numerical (continuous/discrete) vs Categorical vs Binary
- افهم معنى الفراغ قبل أي إجراء
- لا تستخدم ID كميزة تنبؤية
- افحص التسريب الزمني أولًا

---

# المرحلة 3 — تنظيف البيانات (Data Cleaning)

## الفikرة الأساسية

البيانات السريرية **قذرة**: فراغات، تكرارات، أخطاء إدخال، ترميز غير متسق. التنظيف يصلح ما هو خاطئ فعلًا دون تغيير المعنى. **القاعدة الذهبية في مشروعنا:** فراغ في النتائج = 0 (قاعدة طبية) | فراغ في الميزات = Imputation من التدريب فقط.

## الطرق المستخدمة

| الطريقة | ماذا تفعل | متى تُستخدم | الخطر |
|---|---|---|---|
| `Mean Imputation` | ملء بالمتوسط | رقمي متماثل، فراغات قليلة | يشوه التباين |
| `Median Imputation` | ملء بالوسيط | رقمي منحرف (معظم المختبرات) | يقلل التباون |
| `Mode Imputation` | ملء بالأكثر تكرارًا | فئوي | يبالغ في الفئة الأغلبية |
| `Drop Rows` | حذف الصفوف | فراغات عشوائية وقليلة | فقدان بيانات + تحيز |
| `Drop Columns` | حذف العمود | عمود فارغ تقريبًا | فقدان م predictor |
| `Forward/Backward Fill` | نقل القيمة السابقة/التالية | بيانات زمنية متسلسلة | **غير صالح** لصفوف المرضى |

## تقنيات القيم الشاذة (`Outliers`)

| التقنية | كيف تكشف | الأفضل لـ |
|---|---|---|
| `IQR Rule` | خارج Q1−1.5·IQR أو Q3+1.5·IQR | بيانات منحرفة (معظم السريرية) |
| `Z-score` | أكثر من ~3 انحرافات | بيانات شبه طبيعية |
| `Winsorization` | تحديد القيم المتطرفة بدل الحذف | الاحتفاظ بالسجل مع تقليل التأثير |

**متى نحذف؟** خطأ إدخال (BMI=2) → نحذف/نعتبره مفقودًا. **متى نبقي؟** قيمة نادرة حقيقية (AMH=0.1) → إشارة سريرية مهمة.

## `Data Leakage` — أمثلة في IVF

- استخدام `Chemical Pregnancy` للتنبؤ بـ `Clinical Pregnancy`
- تضمين الإجهاض، الولادة، المضاعفات — كلها **بعد** النتيجة
- Imputation/Scaling على كل البيانات قبل Split

## أهم أسئلة الدكتورة

**س1: النتائج الفارغة = 0 لكن الميزات لا — أليس تناقضًا؟**
> لا — **معنى مختلف**. فراغ النتيجة = "لم يحدث" = 0 (قيمة حقيقية). فراغ الميزة = قيمة مجهولة → نقدّرها بـ Median/Mode.

**س2: كيف ضمنت عدم التسريب؟**
> (1) استبعاد أعمدة ما بعد النتيجة؛ (2) كل المعالجة داخل Pipeline على التدريب فقط؛ (3) فحص: AUC ~1.0 = تسريب.

**س3: كيف قررت أن القيمة المتطرفة خطأ وليست حقيقية؟**
> بالمعقولية الفسيولوجية: BMI=2 أو عمر=2 = مستحيل → خطأ. AMH منخفض جدًا = معنى سريري → نبقيه.

**س4: لماذا لا نحذف كل الصفوف التي فيها فراغات؟**
> يُهدر نسبة كبيرة ويُحيّز العينة نحو الحالات "الكاملة" التي تختلف sistematically. Imputation أ principled يحافظ على العينة.

### Cheat Sheet — المرحلة 3

- Outcome فارغ = **0** (قاعدة طبية)
- Feature فارغ = **Median/Mode** (من التدريب فقط)
- لا Imputation قبل Split
- IQR للمنحرف | Z-score للطبيعي
- خطأ إدخال ≠ قيمة نادرة حقيقية

---

# المرحلة 4 — معالجة البيانات (Data Preprocessing)

## الفikرة الأساسية

تحويل البيانات إلى شكل **جاهز للنموذج**: ترميز الفئات، تحجيم الأرقام، اختيار الميزات المفيدة، وهندسة ميزات جديدة من المعرفة الطبية.

## الترميز (`Encoding`)

| الطريقة | كيف | متى | تحذير |
|---|---|---|---|
| `Label Encoding` | كل فئة → رقم (0,1,2…) | نماذج الأشجار | يحقن ترتيبًا زائفًا |
| `One-Hot Encoding` | عمود 0/1 لكل فئة | فئات اسمية، عدد فئات قليل | ينفجر بعدد الفئات الكبير |
| `Ordinal Encoding` | أرقام تحترم ترتيبًا حقيقيًا | فئات مرتبة فعلًا | خطأ إذا الترتيب عشوائي |
| `Target Encoding` | الفئة → متوسط الهدف | فئات عالية التعدد | **خطر تسريب** — تجنّبناه |

**في مشروعنا:** `Residency` و `Fresh/frozen` → One-Hot. `AFC` → One-Hot (الترميز كان فوضويًا: PCO, calm, normal).

## التحجيم (`Scaling`)

| Scaler | التحويل | الأفضل لـ | السلوك مع Outliers |
|---|---|---|---|
| `StandardScaler` | (x−mean)/std | معظم الحالات | حساس للقيم الشاذة |
| `MinMaxScaler` | ضغط في نطاق [0,1] | شبكات عصبية | حساس |
| `RobustScaler` | يستخدم Median & IQR | بيانات فيها outliers | مقاوم |

**الأشجار (XGBoost, RF) لا تحتاج Scaling** — لكن نُبقي Pipeline موحدًا لـ Logistic Regression أيضًا.

## اختيار الميزات (`Feature Selection`)

| الطريقة | الفكرة |
|---|---|
| `Correlation Analysis` | حذف الميزات المرتبطة جدًا (Multicollinearity) |
| `Mutual Information` | أي اعتماد (خطي أو غير خطي) مع الهدف |
| `Model Feature Importance` | ترتيب حسب أهمية النموذج (gain) |
| `SHAP-based Selection` | ترتيب حسب مساهمة Shapley |

## هندسة الميزات (`Feature Engineering`) في IVF

- معدل الإخصاب = مخصّب / محقون
- AMH / عمر الزوجة
- فرق عمر الزوج والزوجة
- أجنة / مخصّب
- عمر الزوجة² (التأثير غير الخطي بعد ~37)

## أهم أسئلة الدكتورة

**س1: لماذا One-Hot لـ AFC وليس Ordinal؟**
> التسميات كانت غير متسقة (poor, average, good, PCO, calm, normal) بدون مقياس monotonic نظيف. One-Hot يبقى صادقًا؛ الشجرة تسترد أي ترتيب تحتاجه.

**س2: الأشجار لا تحتاج Scaling — لماذا Scale؟**
> Pipeline موحد يخدم Logistic Regression أيضًا. Scaling غير ضار للأشجار.

**س3: لماذا Mutual Information وليس Correlation؟**
> Pearson يكتشف الارتباط **الخطي** فقط. علاقات IVF غير خطية (العمر بعد 37). MI يقيس أي اعتماد إحصائي.

### Cheat Sheet — المرحلة 4

- Nominal → `One-Hot` | لا Label Encoding للفئات غير المرتبة
- `StandardScaler` للخطي | أشجار = scale-invariant
- `Mutual Information` > Correlation للعلاقات غير الخطية
- Feature Engineering = حقن معرفة طبية
- لا Target Encoding على بيانات صغيرة

---

# المرحلة 5 — التحليل الاستكشافي (EDA)

## الفikرة الأساسية

**النظر في البيانات قبل النمذجة** — فهم التوزيعات، اكتشاف المشاكل، تكوين فرضيات، واختيار التقنيات المناسبة. EDA يُوجّه كل قرار لاحق (Imputation، Metrics، Model Choice).

## ما نكتشفه وكيف

| ماذا نكتشف | كيف | لماذا يهم |
|---|---|---|
| أنماط الفقدان | عدد/مصفوفة الفراغات | يحدد استراتيجية Imputation |
| عدم التوازن | Count plot للهدف | يحدد Metrics و Stratification |
| الارتباطات | Heatmap | كشف Redundancy |
| التوزيعات المنحرفة | Histograms | Median vs Mean |
| علاقات المتغيرات | Boxplot/Scatter حسب النتيجة | أي Features تفصل الفئات |

## الرسوم المستخدمة

- `Histogram` — توزيع وSkew لميزة رقمية
- `Boxplot` — Spread و Outliers حسب فئة النتيجة
- `Bar/Count Plot` — توازن الفئات
- `Correlation Heatmap` — علاقات خطية pairwise
- `Scatter Plot` — علاقة بين متغيرين
- `Pair Plot` — شبكة scatter/hist لعدة متغيرات

## أهم أسئلة الدكتورة

**س1: ماذا غيّر EDA في الـ Pipeline؟**
> كشف: توزيعات منحرفة → Median Imputation + أشجار؛ ~27% إيجابي → Stratified Split + ROC-AUC/F1؛ ارتباطات خفيفة → لا حذف للMulticollinearity؛ قيم مستحيلة → تنظيف Outliers.

**س2: EDA على كل البيانات أم التدريب فقط؟**
> EDA مفاهيمي يمكن على الكل، لكن أي قرار **يتعلّم parameters** (Imputation، Scaling) يجب أن يأتي من التدريب فقط. Best practice: Split أولًا ثم EDA على التدريب.

**س3: ميزة ترتبط بقوة بالهدف — هل هذا جيد؟**
> ربما — لكن يستدعي الشك. إذا كانت متغيرة **بعد** النتيجة = تسريب. EDA يُفسَّر من منظور **متى** تُعرف كل متغيرة.

### Cheat Sheet — المرحلة 5

- EDA = structured looking-before-leaping
- Histogram → Skew | Boxplot → Separation | Count → Imbalance | Heatmap → Redundancy
- لا EDA على Test Set يُوجّه قرارات
- Correlation ≠ Causation
- أي ميزة "too good" = red flag للتسريب

---

# المرحلة 6 — اختيار الهدف (Target Selection)

## الفikرة الأساسية

الهدف **يُعرّف المشكلة**. تغييره يغيّر التسريب، التوازن، المقاييس، والادّعاء السريري. نختار بالأدلة: نفس Pipeline على ثلاثة أهداف ونقارن.

## المرشحون الثلاثة

| الهدف | التعريف | المعنى السريري | القابلية للتنبؤ |
|---|---|---|---|
| `Chemical Pregnancy` | β-hCG إيجابي | ضعيف — قد لا يستمر | الأسهل (أعلى نسبة) |
| `Clinical Pregnancy` | كيس حمل بالموجات | قوي — endpoint سريري معياري | متوسط — **موصى به** |
| `Live Birth` | ولادة طفل | الأقوى — الهدف النهائي | الأصعب (23%، AUC أقل) |

## التوازن: المعنى vs القابلية للتنبؤ

كل خطوة Chemical → Clinical → Live Birth: **المعنى يزيد** لكن **التنبؤ يصعب** (positives أقل، variance من عوامل ما بعد النقل).

**اختيارنا: `Clinical Pregnancy`** — sweet spot بين المعنى والقابلية للتنبؤ.

## أهم أسئلة الدكتورة

**س1: المريض يريد Live Birth — لماذا ليس الهدف؟**
> سريريًا أتفق — لكن empirically: أقل positive rate (~23%)، أسوأ imbalance، أقل AUC — لأن variance يأتي من أحداث ما بعد النقل مستبعدة كتسريب. نموذج غير موثوق يضلّل. Clinical = meaningful AND reliable.

**س2: Chemical Pregnancy أعطى أعلى AUC — أليس هذا الأفضل؟**
> AUC عالي على endpoint سريري ضعيف يجيب سؤالًا أقل فائدة. Chemical pregnancies كثيرًا تفشل. نُحسّن للسؤال الصحيح لا للرقم الأعلى.

**س3: كيف جعلت القرار موضوعيًا؟**
> نفس Features + Preprocessing + Domain Rule + 5 نماذج على كل هدف → مقارنة positive rate و imbalance و CV ROC-AUC. الأرقام جعلت Clinical Pregnancy الخيار الم defendable.

### Cheat Sheet — المرحلة 6

- Chemical = easy, weak | Clinical = **balanced ✓** | Live Birth = meaningful, hard
- Positive rates: 38% → 28% → 23%
- AUC ينخفض مع كل خطوة
- الهدف يحدد التسريب والمقاييس
- Evidence-based — ليس intuition

---

# المرحلة 7 — تقسيم البيانات (Data Splitting)

## الفikرة الأساسية

التقسيم يُقدّر الأداء على **مرضى لم يرهم النموذج**. بدونه، النموذج الذي يحفظ البيانات يبدو مثاليًا. نستخدم Stratified Split + K-Fold CV لبيانات محدودة وغير متوازنة.

## المجموعات

| المجموعة | الغرض | تُرى أثناء التدريب؟ |
|---|---|---|
| `Training` | تعليم parameters | نعم |
| `Validation` | ضبط Hyperparameters | بشكل غير مباشر |
| `Test` | تقدير نهائي — **مرة واحدة** | لا |

## الاستراتيجيات المستخدمة

- `Stratified 80/20 Split` — الحفاظ على ~27% إيجابي في كل مجموعة
- `Stratified 5-Fold CV` — 5 طيات مع نسبة فئات ثابتة
- K-Fold CV: تقدير أقل variance — كل سجل يُستخدم للتدريب والتحقق

## Overfitting vs Underfitting

| المفهوم | المعنى | العرض |
|---|---|---|
| `Overfitting` | حفظ ضوضاء التدريب | Train عالي، Test منخفض |
| `Underfitting` | بسيط جدًا | Train و Test منخفضان |
| `Bias` | خطأ من افتراضات مبسّطة | Underfitting |
| `Variance` | حساسية لعينة التدريب | Overfitting |

## أهم أسئلة الدكتورة

**س1: لماذا Stratified تحديدًا؟**
> ~27% إيجابي — Split عشوائي قد يعطي folds بنسب مختلفة أو fold بإيجابيات قليلة جدًا. Stratification يثبت النسبة → تقدير عادل وأقل variance.

**س2: لماذا CV إذا كان Test Set موجود؟**
> Test = رقم نهائي واحد (قد يكون lucky/unlucky). K-Fold CV = متوسط K splits → تقدير مستقر لـ **Model Selection**. Test = فحص نهائي unbiased.

**س3: كيف اكتشفت Overfitting؟**
> مقارنة Train vs Validation/Test + spread بين folds. Gap كبير أو variance عالية بين folds = overfitting → زيادة Regularization أو تقليل Complexity.

**س4: 80/20 أم K-Fold — أيهما أفضل؟**
> **كلاهما** — K-Fold للاختيار والضبط | 80/20 Stratified للتقدير النهائي.

### Cheat Sheet — المرحلة 7

- Train = fit | Val = tune | Test = judge **once**
- `Stratified` + `5-Fold CV` + `80/20`
- Overfit = Train >> Test | Underfit = كلاهما منخفض
- Split **قبل** Imputation/Scaling
- CV ROC-AUC ≈ 0.61 ± 0.04 (مستقر)

---

# المرحلة 8 — نماذج التعلم الآلي (ML Models)

## الفikرة الأساسية

خمسة نماذج: خطي (Logistic Regression) كـ baseline، شجرة واحدة (Decision Tree) للفهم، وثلاث ensembles (Random Forest = Bagging، XGBoost/CatBoost = Boosting). للبيانات الجدولية الطبية، **Gradient Boosting المضبوط** عادةً يفوز.

## المفاهيم الأساسية

| المفهوم | المعنى |
|---|---|
| `Entropy` | قياس عدم النقاء — عالي عند 50/50 |
| `Information Gain` | انخفاض Entropy بعد Split — الشجرة تختار الأعلى |
| `Gini Index` | مقياس impurity بديل — أسرع |
| `Bagging` | نماذج متوازية على bootstrap samples → تقليل Variance |
| `Boosting` | نماذج متسلسلة تصحح أخطاء السابق → تقليل Bias |
| `Gradient Boosting` | كل شجرة جديدة تلائم gradient الخسارة |

## النماذج الخمسة

| النموذج | كيف يعمل | Pros | Cons | دورنا |
|---|---|---|---|---|
| `Logistic Regression` | مجموع مرجّح → Sigmoid → احتمال | بسيط، interpretable | خطي — لا interactions | Baseline |
| `Decision Tree` | splits متكررة حسب Gini/Entropy | interpretable، no scaling | overfit، unstable | فهم فقط |
| `Random Forest` | Bagging + feature subsets | robust، low variance | أقل من Boosting المضبوط | Baseline ensemble |
| `XGBoost` | Gradient Boosting + L1/L2 + subsampling | SOTA tabular، SHAP | hyperparameters كثيرة | **النموذج الأساسي** |
| `CatBoost` | Boosting للفئات + ordered boosting | categoricals native | أبطأ | Cross-check |

## Bagging vs Boosting

| | `Bagging` (RF) | `Boosting` (XGB/CB) |
|---|---|---|
| التدريب | متوازي | متسلسل |
| يقلل | Variance | Bias |
| Overfitting | أقل | أعلى (بدون tuning) |
| Tabular | Baseline قوي | **عادةً الأفضل** |

## أهم أسئلة الدكتورة

**س1: الفرق بين Random Forest و XGBoost؟**
> RF = Bagging (أشجار مستقلة متوازية → average → Variance↓). XGBoost = Boosting (متسلسل، كل شجرة تلائم residuals → Bias↓ + regularization). Boosting يتفوق على structured data عند الضبط.

**س2: ما Information Gain؟**
> انخفاض Entropy من Split مرشح. الشجرة تختار Split بأعلى gain. Gini بديل أسرع يعطي أشجارًا مشابهة.

**س3: لماذا Logistic Regression أضعف؟**
> log-odds خطي — لا يمثل interactions (age×AMH) أو التأثير المتسارع للعمر. IVF non-linear و interaction-heavy.

**س4: متى تفضّل Logistic Regression رغم AUC أقل؟**
> عندما الشفافية أهم — regulator يريد معادلة auditable مع odds ratios. أيضًا baseline يُبرّر complexity الـ Boosting.

### Cheat Sheet — المرحلة 8

- Entropy/Gini → splits | Info Gain → أفضل split
- RF = Bagging (Variance) | XGB/CB = Boosting (Bias)
- Logistic = baseline | XGBoost = **primary** | CatBoost = cross-check
- `scale_pos_weight` لل imbalance
- لا Deep Learning على مئات الصفوف الجدولية

---

# المرحلة 9 — تدريب النموذج (Model Training)

## الفikرة الأساسية

التدريب = **تقليل Loss Function** بتعديل Parameters. Parameters يتعلمها النموذج؛ Hyperparameters يضبطها المهندس عبر Random Search + CV على ROC-AUC.

## Parameters vs Hyperparameters

| | `Parameters` | `Hyperparameters` |
|---|---|---|
| يُحدَّد بواسطة | خوارزمية التعلم | المهندس |
| أمثلة | coefficients، split points | learning rate، depth، n_estimators |
| كيف يتغير | تلقائيًا أثناء التدريب | Grid/Random/Bayesian Search |

## Hyperparameters المهمة

- `Learning Rate` — حجم التصحيح في كل خطوة Boosting. صغير = أبطأ لكن أدق | كبير = خطر overshooting
- `Tree Depth` — مستويات Split. أعمق = interactions أكثر + overfit | أقل = أبسط

## استراتيجيات الضبط (`Tuning`)

| الطريقة | كيف | Trade-off |
|---|---|---|
| `Grid Search` | كل تركيبة على شبكة | شامل لكن مكلف |
| `Random Search` | عينات عشوائية | **استخدمناه** — أرخص وغالبًا أفضل |
| `Bayesian Optimization` | نموذج surrogate يقترح configs | الأكثر كفاءة في العينات |

**Loss:** `Log-loss` (Binary Cross-Entropy) — يعاقب probabilities خاطئة واثقة، differentiable، يُعطي probabilities معايرة.

## أهم أسئلة الدكتورة

**س1: لماذا Random Search وليس Grid Search؟**
> Grid ينمو combinatorially. Random Search (Bergstra & Bengio) يجد configs جيدة بعينات أقل لأنه يستكشف قيمًا متنوعة للمعاملات المؤثرة. مناسب لميزانيتنا.

**س2: ما Loss الذي يُقلَّل؟**
> Log-loss — يعاقب confident wrong probabilities، differentiable. Error rate غير differentiable ويتجاهل calibration.

**س3: كيف تضبط بدون تسريب Test Set؟**
> كل Tuning بـ CV داخل Training فقط. Test untouched حتى التقييم النهائي للـ config المختار.

### Cheat Sheet — المرحلة 9

- Training = minimize Loss
- Parameters ← data | Hyperparameters ← search
- `Random Search` + `Stratified 5-Fold CV` + `ROC-AUC`
- Key knobs: `learning rate` + `tree depth`
- Gains over defaults = small (متوقع على بيانات modest)

---

# المرحلة 10 — تقييم النموذج (Model Evaluation)

## الفikرة الأساسية

كل المقايis تُبنى من **Confusion Matrix** (TP, TN, FP, FN). Accuracy **مضللة** مع imbalance (~27% إيجابي). المقياس الرئيسي: **ROC-AUC** + Recall + F1.

## Confusion Matrix

| | | |
|---|---|---|
| `TP` | True Positive | تنبأ نجاح — نجح فعلًا |
| `TN` | True Negative | تنبأ فشل — فشل فعلًا |
| `FP` | False Positive | تنبأ نجاح — فشل (أمل زائف) |
| `FN` | False Negative | تنبأ فشل — نجح (فاتت فرصة) |

## المقايis

| Metric | ماذا يقيس | متى يهم |
|---|---|---|
| `Accuracy` | نسبة الصحيح الكلية | **فقط** عند توازن الفئات |
| `Precision` | TP/(TP+FP) — ثقة في التنبؤات الإيجابية | FP مكلف |
| `Recall / Sensitivity` | TP/(TP+FN) — كم اكتشفنا من الإيجابيين | FN مكلف (الطب) |
| `Specificity` | TN/(TN+FP) | FP مكلف |
| `F1 Score` | harmonic mean of Precision & Recall | imbalance |
| `ROC-AUC` | prob(positive ranks above negative) | **threshold-independent** |
| `PR-AUC` | Area under Precision-Recall | positives نادرة جدًا |

## ROC vs PR

- `ROC Curve` — Recall vs FPR عبر thresholds → AUC = ranking ability
- `PR Curve` — Precision vs Recall → أكثر صدقًا عند positives نادرة

## أهم أسئلة الدكتورة

**س1: لماذا ROC-AUC وليس Accuracy؟**
> ~27% positive — "always fail" = ~73% Accuracy لكن useless. ROC-AUC threshold-independent ويقيس ranking — discriminative ability التي نحتاجها.

**س2: FP أم FN — أيهما أسوأ في IVF؟**
> يعتمد على الاستخدام. FN = يُثبّط مريضًا كان سينجح → Recall مهم. FP = أمل زائف + تكلفة → Precision مهم. نُبلّغ الاثنين ونضبط threshold حسب tolerance العيادة.

**س3: متى PR-AUC بدل ROC-AUC؟**
> positives **نادرة جدًا** — ROC يمكن أن يبدو optimistic بسبب TN الكثيرة. PR-AUC يركز على positive class.

**س4: AUC ~0.62 — ماذا يعني سريريًا؟**
> ~62% من الأزواج (نجاح، فشل) يُرتَّب الناجح أعلى — modest لكن أفضل من chance (0.5). مفيد لـ risk stratification وcounselling — **ليس قرارًا حتميًا**.

### Cheat Sheet — المرحلة 10

- TP/TN/FP/FN = أساس كل شيء
- **ROC-AUC** primary | Recall + F1 secondary
- Accuracy = **misleading** (~73% بـ always-fail)
- Precision = trust in positives | Recall = catch successes
- AUC 0.62 = modest but useful — not failure

---

# المرحلة 11 — الذكاء الاصطناعي القابل للتفسير (Explainable AI)

## الفikرة الأساسية

في الطب، النموذج يجب أن يكون **موثوقًا، قابلًا للمراجعة، وقابلًا للتطبيق**. الأطباء يريدون **لماذا** هذا التنبؤ. بدون Explainability لا عيادة مسؤولة ستستخدم النموذج.

## التقنيات

| التقنية | النطاق | الفكرة | القوة |
|---|---|---|---|
| `Feature Importance` | Global | كم كل ميزة تقلل Loss | ترتيب global سريع |
| `SHAP` | Global + Local | Shapley values — attribution عادل | consistent، directional، per-patient |
| `LIME` | Local | نموذج بسيط حول تنبؤ واحد | model-agnostic؛ أقل استقرارًا |

## أنواع SHAP Plots

| Plot | النطاق | الاستخدام |
|---|---|---|
| `Summary (Beeswarm)` | Global | ترتيب + اتجاه (high/low → prediction) |
| `Bar Plot` | Global | mean \|SHAP\| — ranking نظيف |
| `Waterfall Plot` | Local | **مريض واحد** — من base rate → probability |
| `Force Plot` | Local | عرض compact لمساهمات +/- |

## أهم أسئلة الدكتورة

**س1: ما SHAP value؟**
> مساهمة الميزة في تنبؤ **هذا المريض** — average marginal contribution عبر كل orderings ممكنة (game theory). تُخبر: كم وفي أي اتجاه دفعت probability بعيدًا عن base rate. Contributions تُجمع = التنبؤ.

**س2: SHAP vs LIME؟**
> SHAP: consistency + local accuracy (contributions = prediction exactly). LIME: surrogate محلي قد يكون unstable. SHAP preferred للاعتماد السريري.

**س3: هل SHAP يثبت Causation؟**
> **لا.** يشرح **منطق النموذج** — correlation ≠ causation. نعرضه كـ model transparency ونقارنه بالأدبيات للمعقولية.

### Cheat Sheet — المرحلة 11

- Global: Feature Importance + SHAP summary/bar
- Local: SHAP waterfall/force (per patient)
- SHAP > LIME (consistency)
- Importance ≠ Causation
- Top drivers: wife age, AMH, AFC, number fertilized

---

# المرحلة 12 — اختيار النموذج (Model Selection)

## الفikرة الأساسية

الاختيار **multi-criteria** — ليس contest لرقم واحد. نُقيّم: ROC-AUC (CV)، Robustness، Interpretability، Cost. في الطب، نموذج أوضح قليلًا قد يتفوق على black box.

## معايير الاختيار

| المعيار | نختاره وحده؟ | لماذا |
|---|---|---|
| Highest Accuracy | **لا** | misleading تحت imbalance |
| Highest Recall | **لا** | trivially 100% بـ all-positive |
| Highest ROC-AUC | **نعم — primary** | threshold-independent |
| Fastest | فقط عند tie | السرعة نادرًا > الصحة |
| Most Explainable | **وزن كبير في الطب** | trust/regulation |

## عملية القرار

1. Shortlist بـ CV ROC-AUC (ليس split واحد)
2. Robustness — variance منخفضة بين folds
3. Interpretability — SHAP support
4. Cost/complexity vs gain
5. **XGBoost** يفوز: top AUC + stable + SHAP + cheap

## أهم أسئلة الدكتورة

**س1: نموذجان AUC متقاربان — كيف تختار؟**
> Tie-break: robustness (CV variance) → interpretability → calibration → simplicity (Occam's razor). نموذج أبسط = أسهل trust/deploy/maintain.

**س2: لماذا ليس Deep Learning دائمًا؟**
> على مئات الصفوف الجدولية: overfit، غير interpretable، لا gain حقيقي over gradient boosting. Best model = fit للبيانات + interpretability + cost.

**س3: هل Test Set أثّر على الاختيار؟**
> **لا.** Selection = CV على Training. Test = evaluation واحدة للنموذج المختار.

### Cheat Sheet — المرحلة 12

- Multi-criteria — not single number
- Primary: **CV ROC-AUC**
- Secondary: robustness + SHAP + simplicity
- **XGBoost = primary** | RF/CB = cross-check | Logistic = baseline
- Occam's razor عند tie

---

# المرحلة 13 — قيود المشروع (Project Limitations)

## الفikرة الأساسية

الاعتراف بالقيود **يقوّي** المناقشة — لا يضعفها. كل قيد مُقترن بتأثيره وكيف mitigated.

## القيود والتخفيف

| القيد | التأثير | التخفيف |
|---|---|---|
| Dataset size (~900 rows) | uncertainty أوسع | Regularization + CV + models بسيطة |
| Class imbalance (~27%) | Accuracy misleading | Stratification + class weights + ROC-AUC/F1 |
| Missing features | لا genetics/embryo grading | Feature engineering + future data |
| Overfitting risk | performance optimistic | Regularization + CV + train-only preprocessing |
| Generalization | قد لا ينقل لمراكز أخرى | reporting صادق + external validation |
| No external validation | غير مُختبر خارجيًا | multi-centre validation planned |
| Single-centre | بروتوكول/population واحد | scope واضح + multi-centre needed |

## أهم أسئلة الدكتورة

**س1: AUC modest — هل المشروع فاشل؟**
> **لا.** AUC modest = انعكاس صادق لما يمكن للميزات ما قبل الدورة أن تشرحه. Contribution = pipeline صحيح leak-free + interpretable + target choice evidence-based. Inflated numbers = leakage.

**س2: كيف تثبت Generalization؟**
> External validation على clinics/populations/time periods مختلفة + recalibration. Internal CV ≠ external generalization.

**س3: Single-centre = fatal flaw؟**
> Limitation حقيقي، ليس fatal لـ proof-of-concept. Claims scoped لهذا population + multi-centre validation = next step.

### Cheat Sheet — المرحلة 13

- Modest data + single-centre + no embryo grading = AUC cap
- Internal CV ≠ External validation
- Honest reporting > inflated numbers
- AUC modest ≠ project failure
- Missing predictors = biggest ceiling

---

# المرحلة 14 — التحسينات المستقبلية (Future Improvements)

## الفikرة الأساسية

النشر **بداية** — ليس نهاية. AI طبي = نظام governed continuously: monitored، revalidated، improved.

## مسارات التحسين

| المسار | ماذا يتضمن |
|---|---|
| More & richer data | multi-centre + embryo grading + genetics + sperm + endometrial |
| External & prospective validation | test على clinics/cycles مستقبلية |
| Drift monitoring | detect shift في data/performance → retrain |
| Periodic retraining & recalibration | refit مع تطور protocols/populations |
| Human-in-the-loop | clinician oversight — decision support always |
| Calibration & threshold review | probabilities trustworthy + operating point |
| Fairness & bias auditing | performance across age/BMI/ethnicity |
| MLOps & versioning | data/model versions + audit trails + rollback |

## أهم أسئلة الدكتورة

**س1: ما Data Drift وكيف تتعامل معه؟**
> Distribution incoming data أو feature-outcome relationship يتحول عن training — مثل تغيير stimulation protocol. Monitor distributions + live performance → alert → revalidation + retraining/recalibration + versioned models.

**س2: أي improvement يرفع Performance أكثر؟**
> **Richer features** — embryo morphology + PGT + multi-centre records. Algorithmic tuning = marginal gains. Ceiling = what data can explain.

**س3: كيف تضمن Fairness & Safety over time؟**
> Subgroup audits (age, BMI, ethnicity) + calibration checks + clinician oversight + governance process قبل أي update سريري.

### Cheat Sheet — المرحلة 14

- Deploy = start, not finish
- #1 lever: **richer data** (embryo grading, genetics)
- Drift → monitor → retrain → version
- Human-in-the-loop always
- MLOps + fairness audits + external validation

---

# Cheat Sheet شامل — مراجعة سريعة لكل المراحل

| # | المرحلة | أهم نقطة |
|---|---|---|
| 1 | Problem | Binary Classification + Decision Support |
| 2 | Data Understanding | Feature vs Target + معنى الفراغ |
| 3 | Cleaning | Outcome blank=0 \| Feature blank=Impute (train only) |
| 4 | Preprocessing | One-Hot + StandardScaler + Feature Engineering |
| 5 | EDA | Histogram/Boxplot/Heatmap → decisions |
| 6 | Target | **Clinical Pregnancy** — sweet spot |
| 7 | Splitting | Stratified 80/20 + 5-Fold CV |
| 8 | Models | XGBoost primary, RF/CB cross-check, Logistic baseline |
| 9 | Training | Random Search + CV ROC-AUC + log-loss |
| 10 | Evaluation | ROC-AUC primary, not Accuracy |
| 11 | XAI | SHAP global + local (waterfall) |
| 12 | Selection | Multi-criteria → XGBoost |
| 13 | Limitations | Honest scope + no external validation yet |
| 14 | Future | Richer data + MLOps + drift monitoring |

---

> **ملاحظة:** هذا الملخص مبني بالكامل على محتوى `IVF_ML_Defense_Study_Guide.md` — لا معلومات إضافية خارج الملف.
