# IVF Success Prediction — ML Defense Study Guide

A complete stage-by-stage machine learning pipeline study guide for the IVF/ICSI graduation project.
No code — concepts, workflow, and decision-making for oral defense preparation.

---

## Table of Contents

1. [Stage 1 — Problem Understanding](#stage-1-problem-understanding)
2. [Stage 2 — Data Understanding](#stage-2-data-understanding)
3. [Stage 3 — Data Cleaning](#stage-3-data-cleaning)
4. [Stage 4 — Data Preprocessing](#stage-4-data-preprocessing)
5. [Stage 5 — Exploratory Data Analysis](#stage-5-exploratory-data-analysis)
6. [Stage 6 — Target Selection](#stage-6-target-selection)
7. [Stage 7 — Data Splitting](#stage-7-data-splitting)
8. [Stage 8 — Machine Learning Models](#stage-8-machine-learning-models)
9. [Stage 9 — Model Training](#stage-9-model-training)
10. [Stage 10 — Model Evaluation](#stage-10-model-evaluation)
11. [Stage 11 — Explainable AI](#stage-11-explainable-ai)
12. [Stage 12 — Model Selection](#stage-12-model-selection)
13. [Stage 13 — Project Limitations](#stage-13-project-limitations)
14. [Stage 14 — Future Improvements](#stage-14-future-improvements)

---

## Stage 1 — Problem Understanding {#stage-1-problem-understanding}


### What is Machine Learning?


Machine Learning (ML) is a branch of Artificial Intelligence where a system *learns a function from data* instead of being given explicit rules. Formally (Tom Mitchell): a program learns from experience `E` with respect to a task `T` and performance measure `P`, if its performance on `T`, measured by `P`, improves with `E`. Here `T` = predict IVF success, `E` = the historical patient records, `P` = a metric such as ROC-AUC.


### Why ML instead of traditional programming?


In traditional programming a human writes the rules: `input + rules → output`. IVF success depends on dozens of interacting biological variables (age, ovarian reserve, embryo quality, hormones) with relationships that are *non-linear, noisy, and not fully known to medicine*. No clinician can hand-write reliable if-then rules for this. ML inverts the paradigm: `input + observed outputs → learned rules`. The model discovers the pattern from data.


### What is IVF?


In-Vitro Fertilisation (IVF), and its variant ICSI where a single sperm is injected into an egg, is an assisted-reproduction procedure: eggs are retrieved, fertilised in the lab, cultured into embryos, and transferred to the uterus. It is expensive, emotionally taxing, and has a per-cycle success rate well below 50%, which is exactly why predicting the outcome in advance is valuable.


### What problem are we solving?


Given the features known *before the pregnancy test* (patient demographics, ovarian-reserve markers, stimulation response, embryo data), predict whether the cycle will succeed. Success is operationalised as a pregnancy outcome (chemical / clinical / live birth — see Stage 6).


### Why is this a classification problem (and not regression)?


The outcome is a *discrete category* — success vs. failure (1 vs. 0) — not a continuous quantity. Regression predicts a number on a continuous scale (e.g. a temperature, a price). Predicting a yes/no event is **binary classification**. We can still output a *probability* of success (a continuous value in [0,1]), but the underlying target is categorical, and we evaluate it with classification metrics, not regression error.

> **Subtle point examiners love**
> Outputting a probability does NOT make it regression. The label is categorical; the probability is just the model's calibrated confidence for the positive class. The decision (success/fail) is obtained by thresholding that probability.


### Business vs. medical objective


|  | Business objective | Medical objective |
| --- | --- | --- |
| Goal | Reduce cost & failed cycles; improve clinic outcomes and patient trust | Counsel patients realistically; personalise treatment; avoid futile cycles |
| Who benefits | Clinic / healthcare system | Patient & clinician |
| Success looks like | Higher success-per-cost; better resource allocation | Better-informed decisions, managed expectations, fewer harms |


### Simple Summary

> **Summary**
> We use ML because IVF success follows complex patterns no human can hand-code. It is a binary classification problem (success/failure) where the model outputs a probability. The aim is decision support — for the clinic (efficiency) and the patient (informed counselling).


### Key Concepts to Memorize


**Key terms:** `Supervised learning` · `Binary classification` · `Mitchell's T/E/P` · `Probability vs. label` · `Decision support (not autonomy)` · `Non-linear relationships`


### Common Beginner Mistakes

> **Warning**
> - Calling it regression because the model outputs a probability.
> - Promising the model 'decides' for the doctor — it is decision support only.
> - Confusing the business objective (efficiency) with the medical objective (patient benefit).
> - Framing 'success' vaguely without defining the clinical endpoint.


### Difficult Examiner Questions & Strong Answers


**Q1. Why is ML appropriate here rather than a clinical scoring rule?**

Existing scoring rules (e.g. simple age cut-offs) capture only first-order effects. IVF success arises from interactions (age × ovarian reserve × embryo yield) that are non-linear and patient-specific. ML models such as gradient boosting learn these interactions directly from data and produce a calibrated, individualised probability, which a fixed rule cannot.


**Q2. Is this supervised or unsupervised learning, and why?**

Supervised — every training record has a known outcome label (pregnancy yes/no). The model learns a mapping from features to that label. Unsupervised learning (clustering, dimensionality reduction) has no labels and would answer a different question, e.g. discovering patient subtypes.


**Q3. Could you reframe this as regression?**

Only artificially — e.g. predicting number of gestational sacs, which is still discrete and clinically less useful. The decision the clinic needs is binary (proceed / counsel otherwise), so binary classification with a probability output is the correct framing.


### IVF Project Example

> **Note**
> A 39-year-old patient with low AMH asks her chances before committing to another cycle. A regression of 'embryo count' would not answer her. A classifier returning 'probability of clinical pregnancy = 18%' directly supports the counselling conversation — that is why the framing matters.


---

## Stage 2 — Data Understanding {#stage-2-data-understanding}


### The vocabulary of data


| Term | Definition | IVF example |
| --- | --- | --- |
| Dataset | The full collection of records used to learn from | The ICSI sheet of 927 patients × 27 columns |
| Record (row / instance) | One observation | One patient's single IVF cycle |
| Feature (predictor / variable) | An input column describing the record | Wife age, AMH, BMI, AFC |
| Target (label / outcome) | The column we predict | Clinical pregnancy (1/0) |


### Types of features


| Type | Meaning | IVF example |
| --- | --- | --- |
| Numerical | Quantities expressed as numbers | AMH, BMI, age, dose |
| — Continuous | Can take any value in a range | AMH (2.31 ng/mL), BMI (28.7) |
| — Discrete | Countable whole numbers | Number of embryos transferred, oocytes retrieved |
| Categorical | Labels / groups with no inherent number | AFC quality (poor/average/good), protocol type |
| Binary | A categorical with exactly two values | Fresh vs. frozen, success vs. failure |


### Why is understanding data the first stage?


Models are only as good as the data they are built on — 'garbage in, garbage out'. Before any modelling, the engineer must understand what each column means, its units, its valid range, how it was measured, and how the target is defined. In medical data this is critical because column names are ambiguous, encodings are inconsistent, and a blank cell can mean very different things in different columns.


### What an ML engineer checks before doing anything else

- Shape: how many rows and columns? Is the sample large enough to learn?
- Data types: is a numeric column accidentally stored as text?
- Missingness: which columns have blanks, how many, and what does a blank MEAN?
- Duplicates: are any patients recorded twice?
- Target definition: which column(s) represent the outcome, and how are they coded?
- Plausibility: are there impossible values (an adult BMI of 2, an age of 2)?
- Leakage risk: which columns are only known AFTER the outcome?


### Simple Summary

> **Summary**
> A dataset is rows (records) described by columns (features) plus a target. Features are numerical (continuous/discrete) or categorical (incl. binary). Understanding the data — its meaning, types, missingness, and quirks — must come first, because every later decision depends on it.


### Key Concepts to Memorize


**Key terms:** `Record / feature / target` · `Continuous vs. discrete` · `Categorical vs. binary` · `Garbage in, garbage out` · `Domain meaning of blanks` · `Data dictionary`


### Common Beginner Mistakes

> **Warning**
> - Jumping straight to modelling without reading the data dictionary / column meanings.
> - Treating an ID column as a predictive feature.
> - Assuming a number stored as text is numeric without checking dtype.
> - Assuming every blank means the same thing across columns.


### Difficult Examiner Questions & Strong Answers


**Q1. How did you know which columns were features and which were outcomes?**

By domain reasoning about *time*: a feature must be knowable before the prediction point (embryo transfer / pregnancy test). Demographics, ovarian-reserve markers and embryo counts are pre-outcome features; pregnancy, miscarriage, live birth and obstetric complications are post-outcome and therefore targets or leakage.


**Q2. Why does the distinction between continuous and discrete matter?**

It affects preprocessing and interpretation — continuous variables may need scaling and can have meaningful gradients; discrete counts may be better as-is; categoricals need encoding. Misclassifying a count as continuous, or a category as a number, injects false ordering.


**Q3. Your dataset is single-centre and modest in size — is that adequate?**

It is adequate for a proof-of-concept and a graduation project, but I acknowledge it limits generalisation. I address this in the limitations stage and recommend external, multi-centre validation before any clinical use.


### IVF Project Example

> **Note**
> In our data, AFC is a NUMERIC follicle count in one dataset but a CATEGORICAL quality label (poor/PCO/good) in the other — the same name, different feature type. Recognising this during data understanding prevented us from wrongly merging them.


---

## Stage 3 — Data Cleaning {#stage-3-data-cleaning}


Real clinical data is *dirty*: missing cells, duplicates, typos, impossible values, inconsistent encodings ('NO'/'no'/'0'). Cleaning is required because models cannot train on inconsistent or invalid input, and because dirty data silently biases results. The principle is to fix what is genuinely wrong while changing the data's meaning as little as possible.


### Missing values — the methods


| Method | What it does | When appropriate | Risk |
| --- | --- | --- | --- |
| Mean imputation | Fill with column mean | Numeric, roughly symmetric, few missing | Distorts variance; sensitive to outliers |
| Median imputation | Fill with median | Numeric & skewed (most clinical labs) | Still reduces variance |
| Mode imputation | Fill with most frequent | Categorical features | Over-represents majority category |
| Drop rows | Delete records with missing | Missing completely at random & tiny fraction | Loses data; biases if not random |
| Drop columns | Delete the feature | Column is mostly empty / useless | Loses a potential predictor |
| Forward / backward fill | Carry previous/next value | Time-ordered / longitudinal data | Invalid for unordered patient rows |


### How do we decide which method to use?


Decide by asking (1) *why* is it missing — random, or informative? (2) the feature's type and distribution; (3) how much is missing. Skewed numeric → median; categorical → mode; informative missingness → a dedicated category or a 'missing' indicator. Critically, imputation values must be learned from the *training set only* and applied to the test set, or you leak information.


### Why shouldn't every missing value become zero?


Because for a *feature*, zero is a real measurable value (an AMH of 0 means total ovarian failure) — blanket-zeroing corrupts the variable. But for our *outcome* columns the domain expert stated a blank means the event did not occur, so there 0 is the correct, meaningful value. The lesson: the right action depends on what the blank *means*, which differs between feature and target columns.

> **The decisive nuance in THIS project**
> Outcome columns: missing = negative outcome (0) — a domain rule, NOT statistical imputation, and we drop no rows. Feature columns: missing is handled with median/mode imputation learned on the training fold. Conflating these two is the single most common error here.


### Why medical datasets need special handling


Missingness in medicine is rarely random — a test is often not ordered precisely because the clinician judged it unnecessary, so the *absence* of a value is itself informative. Values also have hard physiological bounds, and errors can be clinically dangerous. This is why we lean on domain expertise, not blind statistics.


### Duplicates


Duplicate rows must be removed because they let the same patient appear in both training and test sets (leakage) and let the model 'memorise' repeated cases, inflating performance. They are detected by checking for identical rows, or identical values across a set of identifying columns.


### Outliers


| Technique | How it flags an outlier | Best for |
| --- | --- | --- |
| IQR rule | Outside Q1−1.5·IQR or Q3+1.5·IQR | Skewed data (most clinical variables) |
| Z-score | More than ~3 SD from the mean | Roughly normal data |
| Winsorization | Caps extremes at a percentile instead of deleting | Keeping the record but limiting influence |


Remove (or treat) an outlier when it is *implausible* — a data-entry error such as BMI = 2 or age = 2. Keep it when it is a *genuine extreme* — a real AMH of 0.1 in a poor responder is clinically vital signal, not noise. The question is always 'error or rare truth?'.


### Data leakage


Leakage is when information that would NOT be available at prediction time leaks into training, giving falsely high performance that collapses in the real world. It is the most dangerous error in applied ML because the model looks excellent yet is useless.

> **IVF leakage examples**
> - Using 'chemical pregnancy' to predict 'clinical pregnancy' — the first is a near-perfect proxy known only after the fact.
> - Including miscarriage, live birth, or obstetric complications — all occur AFTER the outcome we predict.
> - Imputing/scaling using statistics computed over the whole dataset before splitting (the test set leaks into training).


### Simple Summary

> **Summary**
> Cleaning fixes missing values, duplicates, outliers and inconsistencies without distorting meaning. The golden rules here: blanks in outcomes = 0 (domain rule); blanks in features = principled imputation learned on training data only; impossible values are errors, rare-but-real values are signal; and never let post-outcome information leak in.


### Key Concepts to Memorize


**Key terms:** `MCAR / MAR / MNAR` · `Median for skewed` · `Mode for categorical` · `IQR vs. Z-score` · `Winsorization` · `Train-only imputation` · `Leakage` · `Informative missingness`


### Common Beginner Mistakes

> **Warning**
> - Imputing on the full dataset before the train/test split (classic leakage).
> - Filling every blank with 0 regardless of whether it is a feature or target.
> - Deleting genuine clinical extremes as 'outliers'.
> - Using mean on skewed lab values instead of median.
> - Forward-fill on unordered patient rows (only valid for time series).


### Difficult Examiner Questions & Strong Answers


**Q1. You set missing outcomes to 0 but did not impute missing features with 0 — isn't that inconsistent?**

No — it is precisely consistent with what the blanks mean. The clinical expert defined a blank outcome as 'the event did not happen' = 0, a true value. A blank feature is genuinely unknown, so we estimate it with median/mode. Same word ('missing'), different meaning, different correct action.


**Q2. How did you guarantee no data leakage?**

Three safeguards: (1) every post-outcome column was excluded from the features; (2) all learned preprocessing — imputation, scaling, encoding — was placed inside a pipeline fitted on the training fold only; (3) a sanity check — a feature that produced a near-perfect AUC would signal leakage.


**Q3. How did you decide an extreme value was an error rather than real?**

By physiological plausibility. A BMI of 2 or maternal age of 2 is biologically impossible, so it is an entry error and was set to missing then imputed. A very low AMH is implausible to be an error and is clinically meaningful, so it was kept.


**Q4. Why not just drop all rows with any missing value?**

That would discard a large share of patients and bias the sample toward 'complete' cases, who differ systematically from the rest. With informative missingness in medicine, listwise deletion is both wasteful and biased; principled imputation preserves the sample.


### IVF Project Example

> **Note**
> 'Number fertilized' had ~14% missing — imputed with the training-set median. 'Live birth' was blank for ~70% of patients — those are negatives (0) by the domain rule, not missing data to impute. Treating them the same would have been catastrophic.


---

## Stage 4 — Data Preprocessing {#stage-4-data-preprocessing}


### Encoding — turning categories into numbers


| Encoding | How | Use when | Caution |
| --- | --- | --- | --- |
| Label | Each category → an integer (0,1,2…) | Tree models; or as a step before one-hot | Implies a false order for nominal data |
| One-Hot | One 0/1 column per category | Nominal categories, low cardinality | Explodes dimensions if many categories |
| Ordinal | Integers that respect a real order | Genuinely ordered categories | Wrong if order is arbitrary |
| Target (mean) | Category → mean of target | High-cardinality categoricals | Strong leakage risk; needs CV/regularisation |


For IVF, `Residency` and `Fresh/frozen` are nominal → one-hot. `AFC` quality (poor < average < good) is arguably ordinal, but its labels were messy (PCO, calm, normal), so one-hot is the safer, honest choice. Target encoding is avoided — with a small dataset its leakage risk outweighs its benefit.


### Scaling — putting features on comparable ranges


| Scaler | Transformation | Best for | Outlier behaviour |
| --- | --- | --- | --- |
| StandardScaler | (x − mean) / std → mean 0, std 1 | Most cases; assumes ~Gaussian | Sensitive to outliers |
| MinMaxScaler |  |  |  |
| RobustScaler | Uses median & IQR | Data with outliers | Robust to outliers |


### Normalization vs. Standardization


Standardization centres to mean 0 and unit variance (shape preserved, unbounded). Normalization (min–max) squeezes values into a fixed range like [0,1]. Standardization is the default for clinical features with differing units; min–max is favoured when an algorithm expects bounded inputs (e.g. some neural nets).


### When is scaling needed, and why are trees exempt?


Scaling matters for distance- and gradient-based models (logistic regression, SVM, KNN, neural nets) where feature magnitude affects the maths. Tree-based models (Decision Tree, Random Forest, XGBoost, CatBoost) split on *thresholds* of a single feature at a time, so monotonic rescaling does not change which split is chosen — they are scale-invariant. We still scale, harmlessly, so the same pipeline serves both families.


### Feature selection


| Method | Idea | Strength |
| --- | --- | --- |
| Correlation analysis | Drop redundant, highly-correlated features | Simple; removes multicollinearity |
| Mutual information | Measures any (non-linear) dependence with the target | Captures non-linear signal, unlike Pearson r |
| Model feature importance | Rank by a model's internal importance (e.g. gain) | Model-aware; cheap |
| SHAP-based selection | Rank by game-theoretic contribution | Consistent, directional, interpretable |


### Feature engineering


Feature engineering creates new, more informative variables from existing ones, injecting domain knowledge the model would otherwise have to discover from scarce data. Good engineered features can raise performance more than swapping algorithms.

> **IVF-suitable engineered features**
> - Fertilization rate = fertilized / injected (embryo-lab efficiency).
> - Age-adjusted ovarian reserve = AMH / wife age.
> - Husband−wife age gap (paternal-age effect).
> - Embryos per fertilized oocyte (selection pressure).
> - Maternal-age squared (captures the non-linear decline after ~37).


### Simple Summary

> **Summary**
> Preprocessing makes data model-ready: encode categories (one-hot for nominal), scale numeric features (Standard/Robust) for non-tree models, select informative features (MI, importance, SHAP), and engineer domain-driven features. Trees don't need scaling; nominal categories shouldn't be label-encoded as if ordered.


### Key Concepts to Memorize


**Key terms:** `One-hot vs. label vs. ordinal` · `Target encoding leakage` · `Standard vs. MinMax vs. Robust` · `Scale-invariance of trees` · `Mutual information` · `Multicollinearity` · `Feature engineering`


### Common Beginner Mistakes

> **Warning**
> - Label-encoding a nominal feature, implying a fake order (0<1<2).
> - Scaling on the full dataset before splitting (leakage).
> - Using target encoding on a tiny dataset without regularisation.
> - Believing tree models need feature scaling.
> - Engineering features using the target in a leaky way.


### Difficult Examiner Questions & Strong Answers


**Q1. Why did you one-hot encode AFC rather than ordinal-encode it?**

Although ovarian-reserve quality has a natural order, the recorded labels were inconsistent (poor, average, good, but also PCO, calm, normal) with no clean monotonic scale. Imposing arbitrary integers would invent ordering that isn't there. One-hot stays faithful to the data; the tree model can still recover any order it needs.


**Q2. You used tree models that don't need scaling — why scale at all?**

To keep one unified preprocessing pipeline that also serves logistic regression, which does need scaling for convergence and coefficient comparability. Scaling is harmless for trees, so a single pipeline is cleaner and less error-prone than two.


**Q3. Why prefer mutual information over correlation for feature selection?**

Pearson correlation only detects *linear* association. IVF relationships are non-linear (e.g. age effects accelerate after 37). Mutual information measures any statistical dependence, so it won't discard a strongly-but-non-linearly predictive feature that correlation would rate as ~0.


### IVF Project Example

> **Note**
> We engineered 'fertilization rate' from fertilized/injected. It encodes lab efficiency in one number the model would otherwise have to infer from two raw counts — exactly the kind of domain knowledge that helps most when data is limited.


---

## Stage 5 — Exploratory Data Analysis {#stage-5-exploratory-data-analysis}


### Why EDA matters


EDA is the investigative phase where we *look* at the data before modelling — to understand distributions, spot problems, form hypotheses, and choose appropriate techniques. Skipping EDA means making blind preprocessing and modelling choices. It is where the engineer builds intuition about the dataset.


### What we try to detect, and how


| What to detect | How | Why it matters |
| --- | --- | --- |
| Missing patterns | Missingness counts / matrix | Drives imputation strategy; reveals informative missingness |
| Class imbalance | Target count / proportion plot | Dictates metrics, stratification, class weighting |
| Correlations | Correlation heatmap | Reveals redundancy and multicollinearity |
| Skewed distributions | Histograms | Guides median vs. mean, possible transforms |
| Variable relationships | Boxplots / scatter by outcome | Shows which features separate the classes |


### The common visualisations

- Histogram — distribution & skew of a single numeric feature.
- Boxplot — spread, median and outliers, often split by outcome class.
- Bar / count plot — frequency of categories or the target (class balance).
- Correlation heatmap — pairwise linear relationships among numeric features.
- Scatter plot — relationship between two numeric variables.
- Pair plot — grid of scatter/hist for several variables at once.


### What insights are we after?


Which features differ between successful and failed cycles; whether the target is imbalanced; whether features are skewed (favouring median imputation and tree models); whether features are redundant; and whether any variable looks 'too good' — a red flag for leakage.


### Simple Summary

> **Summary**
> EDA is structured looking-before-leaping: histograms (skew), boxplots (separation & outliers), count plots (imbalance), heatmaps (redundancy). It validates assumptions and directly informs cleaning, preprocessing, metric choice and model choice.


### Key Concepts to Memorize


**Key terms:** `Distribution & skew` · `Class imbalance` · `Correlation heatmap` · `Boxplot by class` · `Multicollinearity` · `Hypothesis generation`


### Common Beginner Mistakes

> **Warning**
> - Doing EDA on the test set too (peeking), which biases later choices.
> - Reporting plots without interpreting what they imply for modelling.
> - Ignoring class imbalance discovered during EDA.
> - Confusing correlation with causation.


### Difficult Examiner Questions & Strong Answers


**Q1. What did EDA change about your downstream pipeline?**

It revealed skewed lab distributions (→ median imputation, tree models), a ~27% positive rate (→ stratified split, class weighting, ROC-AUC/F1 over accuracy), mild correlations only (→ no feature dropped for multicollinearity), and impossible values (→ outlier cleaning). Each plot drove a concrete decision.


**Q2. Should EDA be performed on the whole dataset or just the training set?**

Conceptual EDA can be on all data, but any decision that *learns parameters* (imputation values, scaling, feature selection thresholds) must be derived from the training set only to avoid leakage. Best practice is to split first, then explore the training set.


**Q3. A feature correlates strongly with the target in EDA — is that good?**

Possibly, but it warrants suspicion. If it is a post-outcome variable, that strong correlation is leakage, not signal. EDA correlations must be interpreted through the lens of *when* each variable becomes known.


### IVF Project Example

> **Note**
> Boxplots of AMH and 'number fertilized' split by outcome showed clearly higher values in successful cycles, while wife age was lower — early visual confirmation that the model would later rediscover these as its top predictors.


---

## Stage 6 — Target Selection {#stage-6-target-selection}


### What makes a good target?


A good target is (1) *clinically meaningful* — it answers a question people care about; (2) *well-defined and consistently recorded*; (3) *predictable* from the available pre-outcome features; and (4) *not contaminated by leakage*. Often these criteria pull in different directions, and the engineer must balance them.


### The three candidate outcomes


| Target | Definition | Meaning | Predictability |
| --- | --- | --- | --- |
| Chemical pregnancy | Positive β-hCG (biochemical) | Weak — often transient, may not progress | Easiest (highest rate, closest to features) |
| Clinical pregnancy | Ultrasound-confirmed gestational sac | Strong, standard clinical endpoint | Moderate, reliable |
| Live birth | A baby is born | Strongest — the ultimate goal | Hardest (rare, depends on obstetric factors) |


### How an ML engineer compares targets


Empirically and on equal footing: apply the same domain rule (missing = 0) and the same features and pipeline to each candidate, then compare positive rate, class imbalance, and achievable cross-validated ROC-AUC. This converts a subjective debate into an evidence-based decision.


### Medical importance vs. predictive performance


Moving Chemical → Clinical → Live birth, clinical *meaning increases* but *predictability decreases* (fewer positives, more dependence on post-transfer factors we deliberately exclude as leakage). The best target is the one that is *meaningful enough to matter and predictable enough to trust*.

> **Recommended target: Clinical Pregnancy**
> It is the recognised clinical success endpoint (unlike the weak chemical pregnancy) yet remains reliably learnable from pre-cycle features (unlike live birth, whose variance is dominated by unobserved obstetric outcomes). It is the sweet spot of meaning × predictability and is the standard primary endpoint in IVF studies.


### Why target choice is one of the most important decisions


The target *defines the problem*. Change it and you change which features leak, the class balance, the right metrics, and the clinical claim you can make. A brilliant model trained on the wrong target answers the wrong question — so this decision precedes and constrains everything downstream.


### Simple Summary

> **Summary**
> Three outcomes compete: chemical (easy, weak meaning), clinical (balanced — recommended), live birth (meaningful, hard to predict here). We chose evidence-based: same pipeline on each, compare imbalance and ROC-AUC. Clinical pregnancy wins as the best meaning-vs-predictability trade-off.


### Key Concepts to Memorize


**Key terms:** `Clinical endpoint` · `Meaning vs. predictability` · `Surrogate vs. ultimate outcome` · `Positive rate` · `Evidence-based target choice` · `Live birth = aspirational`


### Common Beginner Mistakes

> **Warning**
> - Picking the easiest-to-predict target (chemical) and ignoring its weak clinical value.
> - Insisting on live birth without checking it is predictable from the data at hand.
> - Choosing the target by intuition instead of comparing on equal footing.
> - Forgetting that changing the target changes which columns become leakage.


### Difficult Examiner Questions & Strong Answers


**Q1. Live birth is what patients want — why isn't it your target?**

Clinically I agree it is the ultimate goal, and I present it as the aspirational endpoint and future work. But empirically it had the lowest positive rate (~23%), worst imbalance, and the lowest, least-stable ROC-AUC, because much of its variance comes from post-transfer obstetric events we exclude as leakage. A model that can't predict it reliably would mislead patients. Clinical pregnancy is meaningful AND reliable.


**Q2. Chemical pregnancy gave the highest AUC — isn't the best model the goal?**

High AUC on a clinically weak endpoint answers a less useful question. Chemical pregnancies frequently fail to progress, so predicting them well has limited counselling value. We optimise for the right question, not just the highest number.


**Q3. How exactly did you make this an objective decision?**

We held features, preprocessing and the domain rule constant, trained the same five models on each of the three targets, and compared positive rate, imbalance ratio and cross-validated ROC-AUC. The numbers made clinical pregnancy the defensible choice rather than a matter of opinion.


### IVF Project Example

> **Note**
> Positive rates fell 38% → 28% → 23% across chemical → clinical → live birth, and AUC fell in step. This single trend is the crux of the target argument: each step down the causal chain trades predictability for meaning.


---

## Stage 7 — Data Splitting {#stage-7-data-splitting}


### Why split the data?


To estimate how the model performs on *unseen* patients. If we evaluated on the same data we trained on, a model that simply memorised would look perfect. Splitting gives an honest generalisation estimate and exposes overfitting.


### Train / validation / test


| Set | Purpose | Seen during training? |
| --- | --- | --- |
| Training | Fit model parameters | Yes |
| Validation | Tune hyperparameters / choose models | Indirectly (for selection) |
| Test | Final, untouched estimate of real-world performance | No — used once |


### Split ratios & cross-validation


80/20 and 70/30 are common single splits — 80/20 keeps more data for learning (good for modest datasets); 70/30 gives a larger, more stable test set. **K-Fold cross-validation** rotates the validation fold K times and averages, using all data for both training and validation and yielding a more reliable, lower-variance estimate. **Stratified** splitting/CV preserves the class proportion in every fold — essential under imbalance so a fold isn't starved of positives.


### Overfitting, underfitting, bias, variance


| Concept | Meaning | Symptom |
| --- | --- | --- |
| Overfitting | Memorises training noise; poor generalisation | High train score, low test score |
| Underfitting | Too simple to capture the pattern | Low train AND test score |
| Bias | Error from wrong/oversimplified assumptions | Underfitting |
| Variance | Sensitivity to the particular training sample | Overfitting; unstable across folds |


The **bias–variance trade-off**: reducing one often raises the other. The goal is the sweet spot with lowest total error on unseen data — found via regularisation, sensible model complexity, and validated with cross-validation.


### How an engineer chooses the strategy


For a modest, imbalanced clinical dataset: an 80/20 *stratified* hold-out test set for the final honest estimate, plus *stratified K-Fold* cross-validation on the training portion for model selection and tuning. This combines a stable estimate with an untouched final test.


### Simple Summary

> **Summary**
> Split to measure generalisation honestly. Train fits, validation tunes, test judges once. Use stratified 80/20 + stratified K-Fold CV under imbalance. Watch the bias–variance trade-off: overfit = memorising, underfit = too simple.


### Key Concepts to Memorize


**Key terms:** `Train/val/test` · `Stratification` · `K-Fold CV` · `Overfitting / underfitting` · `Bias–variance trade-off` · `Hold-out vs. CV` · `Touch test once`


### Common Beginner Mistakes

> **Warning**
> - Tuning on the test set, so it is no longer an honest estimate.
> - Non-stratified split that leaves a fold with too few positives.
> - Reporting only training accuracy.
> - Splitting AFTER imputation/scaling (leakage).
> - Using a single random split and over-trusting one number on small data.


### Difficult Examiner Questions & Strong Answers


**Q1. Why stratified splitting specifically?**

With ~27% positives, an ordinary random split can, by chance, give folds with very different positive rates, making estimates noisy and possibly leaving a fold with too few positives to learn from. Stratification fixes the class proportion in every fold, giving fair, comparable, lower-variance evaluation.


**Q2. Why use cross-validation if you already have a test set?**

The single test set gives one final number but is itself a sample and can be lucky/unlucky. K-Fold CV on the training data averages over K splits, giving a more stable estimate for *model selection and tuning*, while the untouched test set provides the final unbiased check.


**Q3. How did you detect overfitting?**

By comparing training vs. validation/test performance and the spread of CV fold scores. A large train-minus-test gap, or high fold-to-fold variance, signals overfitting; we then increase regularisation or reduce model complexity.


**Q4. Is 80/20 or K-Fold better?**

They serve different roles and we used both — K-Fold for robust selection/tuning, an 80/20 stratified hold-out for the final estimate. On small data, CV is especially valuable because it uses every record for validation across folds.


### IVF Project Example

> **Note**
> With 927 patients and ~27% positives, we used a stratified 80/20 split and stratified 5-fold CV. CV ROC-AUC was stable (≈0.61 ± 0.04), confirming the model wasn't overfitting to one lucky split.


---

## Stage 8 — Machine Learning Models {#stage-8-machine-learning-models}


### Foundational ideas first


| Concept | Plain-language meaning |
| --- | --- |
| Entropy | A measure of impurity/disorder in a node — high when classes are mixed 50/50, zero when pure. |
| Information gain | The reduction in entropy achieved by a split — trees pick the split with the highest gain. |
| Gini index | Another impurity measure (prob. of misclassifying a random sample) — faster, used by default in CART. |
| Bagging | Train many models on bootstrap samples in PARALLEL and average — reduces variance (Random Forest). |
| Boosting | Train models SEQUENTIALLY, each fixing the previous one's errors — reduces bias (XGBoost, CatBoost). |
| Gradient boosting | Boosting where each new tree fits the GRADIENT of the loss (the residual errors). |


### The five models, conceptually


**Q1. Logistic Regression — how it works**

A linear model that maps a weighted sum of features through the sigmoid function to a probability in [0,1]. Pros: simple, fast, highly interpretable (coefficients = log-odds), strong baseline, well-calibrated. Cons: assumes a (mostly) linear log-odds relationship and cannot model interactions without manual engineering. Use when: interpretability is paramount and relationships are near-linear; as a baseline. Avoid when: strong non-linear interactions dominate.


**Q2. Decision Tree — how it works**

Recursively splits the data on the feature/threshold that most reduces impurity (Gini/entropy), forming a flowchart of rules. Pros: very interpretable, handles non-linearity, needs no scaling, mixes feature types. Cons: a single tree overfits badly and is unstable (small data changes → different tree). Use when: you need a transparent, rule-based explanation. Avoid when: used alone for final accuracy — prefer an ensemble.


**Q3. Random Forest — how it works**

A BAGGING ensemble of many de-correlated decision trees (bootstrap samples + random feature subsets); predictions are averaged/voted. Pros: robust, low variance, handles non-linearity, little tuning, gives feature importance. Cons: less interpretable than one tree, larger, can be outperformed by boosting on structured data. Use when: a strong, low-effort baseline ensemble is wanted. Avoid when: you need the absolute best ranking and have time to tune boosting.


**Q4. XGBoost — how it works**

An optimised GRADIENT BOOSTING library: trees added sequentially, each fitting the residual errors, with L1/L2 regularisation, subsampling, and `scale_pos_weight` for imbalance. Pros: state-of-the-art on tabular data, models complex interactions, regularised against overfitting, fast, excellent SHAP support. Cons: more hyperparameters; can overfit if untuned; less transparent than linear models. Use when: tabular medical data and top performance matter (our primary model). Avoid when: data is tiny/extremely noisy or full transparency is legally required without SHAP.


**Q5. CatBoost — how it works**

A gradient-boosting library specialised for categorical features, using ordered boosting and ordered target statistics to reduce the prediction-shift form of leakage; strong with default settings. Pros: handles categoricals natively, robust defaults, ordered boosting curbs overfitting/leakage, competitive accuracy. Cons: slower to train, heavier library. Use when: many categorical features or a strong cross-check on XGBoost is wanted. Avoid when: an all-numeric, latency-critical setting where a lighter model suffices.


### Bagging vs. Boosting at a glance


|  | Bagging (Random Forest) | Boosting (XGBoost/CatBoost) |
| --- | --- | --- |
| Training | Parallel, independent trees | Sequential, error-correcting trees |
| Mainly reduces | Variance | Bias |
| Overfitting risk | Lower (averaging) | Higher if untuned (mitigated by regularisation) |
| Typical tabular winner | Strong baseline | Usually best when tuned |


### Simple Summary

> **Summary**
> Trees split to reduce impurity (Gini/entropy, info gain). Bagging (Random Forest) averages parallel trees to cut variance; boosting (XGBoost, CatBoost) builds sequential trees to cut bias. Logistic regression is the interpretable linear baseline. For tabular medical data, tuned gradient boosting usually wins.


### Key Concepts to Memorize


**Key terms:** `Entropy / Gini / info gain` · `Bagging vs. boosting` · `Gradient boosting = fit residuals` · `scale_pos_weight` · `Ordered boosting (CatBoost)` · `Sigmoid / log-odds` · `Ensemble`


### Common Beginner Mistakes

> **Warning**
> - Using a single decision tree as the final model (high variance).
> - Claiming Random Forest is boosting (it is bagging).
> - Leaving XGBoost untuned and then concluding it is 'no better' than RF.
> - Ignoring class imbalance settings (scale_pos_weight / class weights).
> - Choosing deep learning for a few hundred tabular rows.


### Difficult Examiner Questions & Strong Answers


**Q1. Explain the core difference between Random Forest and XGBoost.**

Both are tree ensembles, but Random Forest is *bagging* — many independent trees trained in parallel on bootstrap samples, then averaged to reduce variance. XGBoost is *boosting* — trees built sequentially, each one fitting the gradient of the loss (the residual errors of the current ensemble), reducing bias, with regularisation to control overfitting. Boosting usually edges out bagging on structured data when properly tuned.


**Q2. What is information gain and why do trees use it?**

Information gain is the drop in entropy (impurity) produced by a candidate split. A tree evaluates possible splits and picks the one with the highest gain, because that split best separates the classes. Gini index is an alternative impurity measure that is cheaper to compute and gives similar trees.


**Q3. Why might logistic regression underperform here?**

It models the log-odds as a linear combination of features and cannot, by itself, represent interactions like age×AMH or the accelerating age effect. IVF success is non-linear and interaction-heavy, so unless we hand-engineer those terms, logistic regression underfits relative to tree ensembles.


**Q4. When would you actually prefer logistic regression despite lower AUC?**

When transparency and statistical inference matter more than a small accuracy gain — e.g. if a regulator requires a fully specified, auditable equation with interpretable odds ratios, or the relationships are genuinely near-linear. It is also the right first baseline to justify the added complexity of boosting.


### IVF Project Example

> **Note**
> On our data, tuned XGBoost led on ROC-AUC for clinical pregnancy, with Random Forest and CatBoost close behind and logistic regression weakest — consistent with non-linear, interaction-driven biology. We kept XGBoost as primary and CatBoost as a cross-check.


---

## Stage 9 — Model Training {#stage-9-model-training}


### What does 'training' actually mean?


Training is an optimisation process: the model adjusts its internal *parameters* to minimise a *loss function* that measures how wrong its predictions are on the training data. Learning = iteratively reducing that loss (e.g. via gradient descent for logistic regression, or by adding error-correcting trees in boosting).


### How does a model learn? What is a prediction?


The model is shown features and the true label, computes a prediction, measures the error via the loss, and updates parameters to reduce future error — repeating over many examples/iterations. A *prediction* is the model's output for new input: here, a probability of IVF success, later thresholded into success/failure.


### Parameters vs. hyperparameters


|  | Parameters | Hyperparameters |
| --- | --- | --- |
| Set by | The learning algorithm (from data) | The engineer (before training) |
| Examples | Logistic-regression coefficients; tree split points | Learning rate, tree depth, n_estimators |
| Changed how | Automatically during training | Via search (grid/random/Bayesian) |


### Two hyperparameters to understand deeply

- Learning rate — how big a correction each boosting step makes. Small = slower but more accurate/stable (less overfitting); large = faster but risks overshooting.
- Tree depth — how many split levels a tree may have. Deeper = captures more interactions but overfits; shallow = simpler, more general.


### Tuning strategies


| Method | How it searches | Trade-off |
| --- | --- | --- |
| Grid Search | Tries every combination on a predefined grid | Exhaustive but expensive; grid may miss good values |
| Random Search | Samples random combinations | Cheaper, often finds good configs faster; not exhaustive |
| Bayesian Optimization | Builds a surrogate model to propose promising configs | Most sample-efficient; more complex to set up |


Each candidate configuration is scored with **cross-validation** (so the choice generalises), optimising the metric we care about (ROC-AUC here). We used Random Search + stratified CV — a strong cost/quality balance for this dataset.


### Simple Summary

> **Summary**
> Training = minimising a loss by adjusting parameters. Parameters are learned from data; hyperparameters are set by us and tuned via grid/random/Bayesian search, each candidate scored by cross-validation on ROC-AUC. Learning rate and tree depth are the key boosting knobs.


### Key Concepts to Memorize


**Key terms:** `Loss function` · `Gradient descent` · `Parameters vs. hyperparameters` · `Learning rate` · `Tree depth` · `Grid / Random / Bayesian search` · `CV-scored tuning`


### Common Beginner Mistakes

> **Warning**
> - Confusing parameters with hyperparameters.
> - Tuning hyperparameters on the test set instead of CV.
> - Optimising accuracy when the data is imbalanced (should be ROC-AUC/F1).
> - Using a huge learning rate and overfitting, or a tiny one and never converging.
> - Grid-searching an enormous space when random search would be far cheaper.


### Difficult Examiner Questions & Strong Answers


**Q1. Why Random Search instead of Grid Search?**

With several hyperparameters, a grid grows combinatorially and wastes budget on unimportant dimensions. Random search samples the space and, per Bergstra & Bengio, typically finds configurations as good or better in far fewer trials because it explores more distinct values of the influential parameters. For our compute budget it was the efficient choice.


**Q2. What loss does your model minimise, and why not just minimise error rate?**

It minimises log-loss (binary cross-entropy), which penalises confident wrong probabilities and is differentiable, enabling gradient-based optimisation. Raw error rate is non-differentiable and ignores probability calibration; log-loss yields better-ranked, better-calibrated probabilities, which is what we ultimately threshold.


**Q3. How do you tune without leaking the test set?**

All tuning is done with cross-validation inside the training data only; the test set is untouched until the final evaluation of the single chosen configuration. This keeps the test estimate unbiased.


### IVF Project Example

> **Note**
> We tuned XGBoost/CatBoost with Random Search over depth, learning rate, n_estimators, subsample and regularisation, scoring each by stratified 5-fold CV ROC-AUC. The gains over defaults were small — expected on a modest dataset — which itself is an honest finding.


---

## Stage 10 — Model Evaluation {#stage-10-model-evaluation}


### The confusion matrix — the foundation


Every classification metric is built from four counts: True Positives (TP), True Negatives (TN), False Positives (FP — predicted success, actually failed), and False Negatives (FN — predicted failure, actually succeeded). The confusion matrix lays these out and makes the *types* of errors visible, which a single accuracy number hides.


### The metrics


| Metric | Measures (in words) | When it matters |
| --- | --- | --- |
| Accuracy | Fraction of all predictions that are correct | Only when classes are balanced |
| Precision | Of predicted-positives, how many are truly positive (TP/(TP+FP)) | When false positives are costly |
| Recall / Sensitivity | Of actual positives, how many we caught (TP/(TP+FN)) | When missing a positive is costly (most medicine) |
| Specificity | Of actual negatives, how many we correctly ruled out (TN/(TN+FP)) | When false alarms are costly |
| F1 score | Harmonic mean of precision & recall | Imbalanced data; balance both error types |
| ROC-AUC | Prob. a random positive ranks above a random negative | Threshold-independent, robust to imbalance |
| PR-AUC | Area under precision–recall curve | Very imbalanced data, focus on positive class |


### ROC vs. PR curves


The **ROC curve** plots recall (TPR) against the false-positive rate across all thresholds; its area (AUC) summarises ranking ability independent of any single threshold. The **PR curve** plots precision against recall and is more informative when positives are rare, because it ignores the (often large) true-negative count that can flatter ROC-AUC.


### Which metric for imbalanced medical data?

> **Primary: ROC-AUC; report Recall, F1, PR-AUC alongside**
> Accuracy is misleading under imbalance — a model predicting 'always fail' scores ~73% accuracy on a 27%-positive target yet is useless. ROC-AUC measures ranking ability regardless of threshold and is robust to imbalance; recall captures how many true successes we find; F1 balances precision and recall; PR-AUC focuses on the rare positive class.


### Simple Summary

> **Summary**
> All metrics derive from the confusion matrix. Accuracy lies under imbalance. Precision = trust in positive predictions; recall/sensitivity = coverage of true positives; specificity = coverage of true negatives; F1 balances precision/recall; ROC-AUC and PR-AUC are threshold-independent. For imbalanced medical data, lead with ROC-AUC + recall + F1.


### Key Concepts to Memorize


**Key terms:** `TP/TN/FP/FN` · `Precision vs. recall` · `Sensitivity = recall` · `Specificity` · `F1 (harmonic mean)` · `ROC-AUC` · `PR-AUC` · `Accuracy paradox`


### Common Beginner Mistakes

> **Warning**
> - Reporting accuracy on imbalanced data and declaring success.
> - Confusing precision with recall.
> - Optimising one metric while ignoring the clinical cost of FN vs. FP.
> - Evaluating only at threshold 0.5 without considering the operating point.
> - Forgetting PR-AUC when positives are rare.


### Difficult Examiner Questions & Strong Answers


**Q1. Why ROC-AUC as your primary metric rather than accuracy?**

Because our target is imbalanced (~27% positive). Accuracy can be high simply by predicting the majority class and tells us nothing about ranking the minority positives. ROC-AUC is threshold-independent and measures the model's ability to rank a true success above a true failure — exactly the discriminative ability we need — and it is robust to the class ratio.


**Q2. In IVF, which is worse — a false positive or a false negative?**

It depends on the clinical use. A false negative (telling a patient who would have succeeded that prospects are poor) may wrongly discourage a viable cycle, so recall is important. A false positive can raise false hope and waste resources, so precision matters too. We therefore report both and tune the decision threshold to the clinic's tolerance rather than fixing 0.5.


**Q3. When would you prefer PR-AUC over ROC-AUC?**

When the positive class is very rare. ROC-AUC includes the true-negative count, which is large under heavy imbalance and can make the curve look optimistic. PR-AUC focuses on precision and recall for the positive class, giving a more honest picture of minority-class performance.


**Q4. What does an AUC of ~0.62 actually mean clinically?**

It means that given one random successful and one random failed cycle, the model ranks the successful one higher about 62% of the time — modest but better than chance (0.5). It reflects that pre-cycle features only partially determine outcome; it is useful for risk stratification and counselling, not for deterministic decisions.


### IVF Project Example

> **Note**
> Our confusion matrix showed the model caught a meaningful share of true pregnancies (recall) at the cost of some false positives. Reporting accuracy alone (~0.6–0.7) would have hidden this trade-off; ROC-AUC + recall + F1 told the real story.


---

## Stage 11 — Explainable AI {#stage-11-explainable-ai}


### Why explainability is essential in medicine


A clinical model must be *trusted, audited, and acted upon*. Clinicians need to know *why* a prediction was made; regulators require transparency; and unexplained models can hide bias or leakage. Explainable AI turns a black box into an accountable decision-support tool — without it, no responsible clinic would deploy the model.


### The techniques


| Technique | Scope | Idea | Strength |
| --- | --- | --- | --- |
| Feature importance | Global | How much each feature reduces loss overall | Quick global ranking |
| SHAP | Global + local | Game-theoretic fair attribution per prediction | Consistent, directional, per-patient |
| LIME | Local | Fit a simple model around one prediction | Model-agnostic, intuitive; less stable than SHAP |


### SHAP plot types — when to use each

- Summary (beeswarm) plot — GLOBAL: ranks features and shows how high/low feature values push predictions up or down across all patients.
- Bar plot — GLOBAL: mean absolute SHAP value per feature, a clean importance ranking.
- Waterfall plot — LOCAL: for ONE patient, shows how each feature moved the prediction from the base rate to the final probability.
- Force plot — LOCAL: a compact one-patient view of competing positive/negative contributions.


### When should each be used?


Use global feature importance / SHAP bar+summary to explain the model *as a whole* (defense, model governance). Use SHAP waterfall/force or LIME to explain a *single patient's* prediction in the consultation room. SHAP is preferred overall because it is consistent and gives both views; LIME is a useful, lighter, model-agnostic alternative for local explanations.


### Simple Summary

> **Summary**
> Explainability builds trust and meets regulation. Feature importance and SHAP (summary/bar) explain the model globally; SHAP waterfall/force and LIME explain individual predictions. SHAP is the gold standard because it is theoretically consistent and works at both global and local levels.


### Key Concepts to Memorize


**Key terms:** `Global vs. local explanation` · `SHAP (Shapley values)` · `LIME` · `Summary / bar / waterfall / force` · `Directional contribution` · `Model governance`


### Common Beginner Mistakes

> **Warning**
> - Treating feature importance as causation.
> - Showing SHAP plots without interpreting positive vs. negative contributors.
> - Using only global explanations when clinicians need per-patient reasons.
> - Assuming explainability fixes a leaky or biased model (it only reveals it).


### Difficult Examiner Questions & Strong Answers


**Q1. What exactly is a SHAP value?**

It is the feature's contribution to a single prediction, computed as its average marginal contribution across all possible orderings of the features — borrowed from cooperative game theory (Shapley values). It tells us, for THIS patient, how much and in which direction each feature pushed the predicted probability away from the population base rate, and these contributions sum to the prediction.


**Q2. SHAP vs. LIME — which and why?**

We chose SHAP as primary because it has strong theoretical guarantees (consistency and local accuracy — contributions sum exactly to the prediction) and provides both global and local views with stable results. LIME is model-agnostic and intuitive but builds a local surrogate that can be unstable across runs. SHAP's consistency is critical when clinicians rely on the explanation.


**Q3. Does SHAP prove causation?**

No. SHAP explains the *model's* reasoning — which features it relied on — not the underlying biological causation. A feature can be important to the model through correlation. We present SHAP as model transparency, and corroborate the findings against medical literature for plausibility, not as causal proof.


### IVF Project Example

> **Note**
> SHAP consistently surfaced wife age, AMH, AFC and number-fertilized as top drivers — matching reproductive medicine. A waterfall plot for one patient showed low AMH and advanced age pulling her predicted probability down from the ~27% base rate, exactly the kind of explanation a clinician can discuss with her.


---

## Stage 12 — Model Selection {#stage-12-model-selection}


### How engineers actually decide


Model selection is multi-criteria, not a single-number contest. We weigh predictive performance (on the right metric), robustness (CV stability), interpretability, training/inference cost, and fit to constraints (data size, regulation). The 'best' model is the one that best satisfies the *project's* priorities, justified with evidence.


### Should you pick the highest…?


| Criterion | Pick it as sole basis? | Why / why not |
| --- | --- | --- |
| Highest accuracy | No | Misleading under class imbalance |
| Highest recall | Not alone | Trivially 100% by predicting all-positive; must pair with precision |
| Highest ROC-AUC | Primary, yes | Threshold-independent, imbalance-robust ranking quality |
| Fastest model | Only if tie / latency-critical | Speed rarely outranks correctness in counselling |
| Most explainable | Heavily weighted in medicine | Needed for trust/regulation; may accept tiny AUC loss |


### The decision process in practice

- Shortlist by the primary metric (cross-validated ROC-AUC), not a single split.
- Check robustness — low variance across CV folds.
- Confirm interpretability is achievable (SHAP support).
- Consider cost and complexity relative to the gain.
- Choose the model that wins on the primary metric while meeting the interpretability and robustness bar — then justify why the alternatives were not chosen.


### Simple Summary

> **Summary**
> Don't crown the highest accuracy. Select on cross-validated ROC-AUC, subject to robustness and interpretability constraints and cost. In medicine, a slightly less accurate but explainable, stable model can beat an opaque one. Always justify why the runners-up lost.


### Key Concepts to Memorize


**Key terms:** `Multi-criteria selection` · `CV-based comparison` · `Performance vs. interpretability` · `Robustness/stability` · `Occam's razor` · `Cost of complexity`


### Common Beginner Mistakes

> **Warning**
> - Selecting on a single test-split number rather than CV.
> - Maximising recall alone (the all-positive trap).
> - Choosing a complex model for a negligible gain over a simple one.
> - Ignoring interpretability requirements of a medical setting.


### Difficult Examiner Questions & Strong Answers


**Q1. Two models have nearly identical ROC-AUC — how do you choose?**

I break the tie on the secondary criteria: robustness (lower CV variance), interpretability (SHAP clarity), calibration, and simplicity/cost. If a simpler or more interpretable model matches a complex one within noise, I prefer it (Occam's razor) because it is easier to trust, deploy, and maintain in a clinical setting.


**Q2. Why not just always pick deep learning or the most powerful model?**

Power without fit to the problem is a liability. On a few hundred tabular rows, a high-capacity model overfits, is hard to interpret, and gives no real accuracy benefit over gradient boosting. The 'best' model respects the data size, interpretability needs, and cost — here that is tuned gradient boosting, not deep learning.


**Q3. Did you let the test set influence model selection?**

No. Selection used cross-validated scores on the training data; the test set was reserved for a single final evaluation of the chosen model, so the comparison remained unbiased.


### IVF Project Example

> **Note**
> XGBoost was selected as primary: top CV ROC-AUC, stable across folds, fully explainable via SHAP, and cheap to train. Random Forest and CatBoost were close and kept as cross-checks; logistic regression remained the interpretable baseline that justified the added complexity.


---

## Stage 13 — Project Limitations {#stage-13-project-limitations}


Acknowledging limitations honestly is a hallmark of mature research and strengthens — not weakens — a defense. Each limitation below is paired with its impact and how we mitigated or would mitigate it.


| Limitation | Impact | Mitigation |
| --- | --- | --- |
| Dataset size (hundreds–~900 rows) | Limits complex models; wider performance uncertainty | Used regularised models, CV, kept models simple |
| Class imbalance (~27% positive) | Biases toward majority; accuracy misleading | Stratification, class weights, ROC-AUC/F1, threshold tuning |
| Missing / limited features | No genetics, sperm quality, embryo grading, endometrial detail | Domain feature engineering; flagged as future data needs |
| Overfitting risk | Optimistic in-sample performance | Regularisation, CV, train-only preprocessing |
| Generalization | May not transfer to other populations | Honest reporting; recommend external validation |
| External validation | Not yet validated on outside data | Planned multi-centre validation before any use |
| Single-centre data | Reflects one clinic's protocols/population | State scope; multi-centre data needed for robustness |


### Simple Summary

> **Summary**
> The main limits are modest single-centre data, class imbalance, missing clinically important features, and the absence of external validation — together capping achievable performance and generalisation. We mitigated within the data we had and are transparent about what remains.


### Key Concepts to Memorize


**Key terms:** `Single-centre bias` · `Sample-size limits` · `Class imbalance` · `Internal vs. external validation` · `Generalisation gap` · `Missing predictors`


### Common Beginner Mistakes

> **Warning**
> - Hiding limitations or claiming clinical readiness.
> - Blaming low AUC solely on the algorithm rather than data constraints.
> - Confusing internal CV with external validation.
> - Overclaiming generalisation from one clinic's data.


### Difficult Examiner Questions & Strong Answers


**Q1. Your ROC-AUC is modest — is the project a failure?**

No. The modest AUC is an honest reflection of how much pre-cycle features can explain a biologically stochastic outcome on a single-centre dataset, after rigorously excluding leakage. The contribution is a correct, leak-free, interpretable pipeline and an evidence-based target choice — a sound methodology that would improve with richer, multi-centre data. Inflated numbers would more likely indicate leakage.


**Q2. How would you prove this model generalises?**

Through external validation on data from different clinics, time periods and populations, reporting performance and recalibration there. Internal cross-validation only estimates generalisation within this cohort; true generalisation requires out-of-distribution testing.


**Q3. Isn't single-centre data a fatal flaw?**

It is a real limitation, not a fatal flaw for a proof-of-concept. It bounds the claims we can make — we present this as decision-support methodology validated internally, explicitly scoped to this population, with multi-centre validation as the required next step before clinical use.


### IVF Project Example

> **Note**
> We lack embryo morphology grading and genetic screening — among the strongest known predictors of IVF success. Their absence alone caps achievable AUC; acknowledging this frames our result fairly and motivates the data-collection roadmap.


---

## Stage 14 — Future Improvements {#stage-14-future-improvements}


### How real-world medical AI improves after deployment


Deployment is the beginning, not the end. Production medical AI is a continuously governed system: monitored, revalidated, and improved as new data and evidence arrive.


| Improvement avenue | What it involves |
| --- | --- |
| More & richer data | Multi-centre collection; add embryo grading, genetics, sperm metrics, endometrial data |
| External & prospective validation | Test on other clinics and on future cycles before trusting it |
| Drift monitoring | Detect when incoming data or performance drifts from training; trigger retraining |
| Periodic retraining & recalibration | Refit and re-calibrate probabilities as protocols and populations evolve |
| Human-in-the-loop | Clinician oversight; model remains decision support, never autonomous |
| Calibration & threshold review | Keep probabilities trustworthy; adjust operating point to clinical goals |
| Fairness & bias auditing | Check performance across age, BMI, ethnicity subgroups; correct disparities |
| MLOps & versioning | Track data/model versions, reproducibility, rollback, audit trails |


### Simple Summary

> **Summary**
> After deployment, medical AI is monitored for drift, periodically retrained and recalibrated, externally and prospectively validated, audited for fairness, and kept under clinician oversight — all within an MLOps framework with versioning and audit trails.


### Key Concepts to Memorize


**Key terms:** `Data drift` · `Retraining loop` · `Calibration` · `Prospective validation` · `Fairness auditing` · `Human-in-the-loop` · `MLOps` · `Model governance`


### Common Beginner Mistakes

> **Warning**
> - Treating a deployed model as 'finished' and never monitoring it.
> - Ignoring data drift until performance has already degraded.
> - Skipping fairness audits across patient subgroups.
> - No versioning, so results can't be reproduced or rolled back.


### Difficult Examiner Questions & Strong Answers


**Q1. What is data drift and how would you handle it?**

Data drift is when the distribution of incoming data (or the feature–outcome relationship) shifts away from the training distribution — e.g. a clinic changes its stimulation protocol. I would monitor input distributions and live performance, alert when they deviate, and trigger revalidation and retraining/recalibration on recent data, with versioned models so changes are auditable and reversible.


**Q2. What single improvement would most raise performance?**

Richer features — especially embryo morphology grading and genetic/PGT data, plus more multi-centre records. Algorithmic tuning gave only marginal gains; the ceiling here is set by what the data can explain, so better and more data is the highest-leverage improvement.


**Q3. How do you ensure the model stays fair and safe over time?**

Through ongoing subgroup performance audits (age, BMI, ethnicity), calibration checks, clinician oversight on every prediction, and a governance process that revalidates before any model update reaches clinical use.


### IVF Project Example

> **Note**
> A realistic roadmap: (1) collect embryo-grading and multi-centre data; (2) externally validate and recalibrate; (3) deploy behind clinician review with drift monitoring and fairness audits; (4) retrain on a schedule. This turns a graduation prototype into a responsibly governed clinical tool.


---
