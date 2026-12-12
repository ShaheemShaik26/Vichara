# CJPE Baseline Model

## Strong sparse benchmark (new application default)

`train_cjpe_strong_experiment.py` performs validation-first selection across
word unigram/bigram Logistic Regression, LinearSVM, and exact-source-token
repair arms on the ILDC_multi training and validation splits. The winning
candidate was word unigram/bigram TF-IDF with a class-balanced
`LogisticRegression(C=1)`, fitted on `multi_train` for selection and refitted
on `multi_train + multi_dev` for the official test run.

| Split | Accuracy | Macro F1 |
|---|---:|---:|
| Validation (`multi_dev`) | 0.6942 | 0.6921 |
| Official test | 0.6585 | 0.6558 |

The test 95% bootstrap intervals are 0.6348-0.6823 for accuracy and
0.6321-0.6801 for macro F1 (2,000 resamples, seed 42). The checkpoint is
`storage/checkpoints/prediction/cjpe_strong_best.joblib`, and recorded metrics
are in `storage/experiment_results/cjpe_strong_experiment.json`.

This improves the stored original baseline test result (0.6355 accuracy,
0.6312 macro F1), but it does **not** cross the base paper's reported 77.78%
accuracy and 77.79 macro F1. The difference is most likely attributable to the
paper's hierarchical XLNet+BiGRU transformer and GPU training protocol. This
result is also retrospective: full judgments can contain outcome language and
do not establish pre-judgment prediction performance.

## Dataset and split

The trained baseline uses `Exploration-Lab/IL-TUR`, configuration `cjpe`, revision
`script`, with the dataset builder enabled after explicit user authorization.
It trains on the official `single_train` split (5,082 examples), monitors
`single_dev` (2,511), and evaluates once on the official `test` split (1,517).
The `expert` explanation split is not used for fitting or threshold selection.

The dataset defines label index 0 as `REJECTED` and index 1 as `ACCEPTED`. The
training script reads the Hugging Face ClassLabel names rather than assuming
numeric encodings. For the app, `ACCEPTED` maps to `ALLOWED`; `REJECTED` maps to
`DISMISSED`.

**Split caveat:** `single_dev` contains all 1,517 IDs and exact texts from the
shared official `test` split (the 994-row `multi_dev` plus those 1,517 test
cases). The stored baseline reports `single_dev` metrics, but that score is
not an independent validation estimate. The baseline uses fixed parameters
and did not fit on `single_dev`; nevertheless, that split must not be used for
future model selection or claimed as separate from test.

## Model

- Word and bigram TF-IDF, sublinear term frequency, 50,000 maximum features.
- Class-balanced Logistic Regression, seed 42, up to 2,000 iterations.
- Checkpoint: `storage/checkpoints/prediction/cjpe_tfidf.joblib`.
- Metrics: `storage/experiment_results/cjpe_tfidf.json`.

## Recorded results

| Split | Accuracy | Macro F1 |
|---|---:|---:|
| Validation (`single_dev`) | 0.6495 | 0.6456 |
| Official test | 0.6355 | 0.6312 |

Test weighted F1 is 0.6310. The official test confusion matrix is ordered
`ACCEPTED`, `REJECTED`: `[[400, 362], [191, 564]]`. These are actual results from
the recorded run, not benchmark claims for other models.

## Interpretation and limitations

The input is the full judgment text and can contain reasoning and outcome
language. Therefore this is retrospective full-document classification, not a
valid estimate of what could be predicted before a judgment. Model probability
outputs are uncalibrated. The model is a baseline and does not provide legal
advice or a binding prediction.

Reproduce the audit and training from the repository root:

```powershell
python ml/scripts/audit_iltur.py --configs cjpe
python ml/scripts/train_cjpe_baseline.py
```

## ILDC_multi experiment (not the application default)

A separate, validation-selected experiment was run on the official
`multi_train` (32,305 examples) and `multi_dev` (994 examples) splits. The final
candidate uses 35,000-feature word unigram TF-IDF (`float32`, `min_df=2`,
sublinear TF) and a class-balanced `SGDClassifier(loss="log_loss")` with
`alpha=1e-5`, seed 42, early stopping, and averaged weights. Preprocessing was
fit on `multi_train` for candidate selection; after selecting on validation
macro F1 (accuracy tie-break), the model was refit on `multi_train + multi_dev`.
The compared regularization values were `alpha=1e-5` and `alpha=1e-4`; both
completed without convergence warnings.

The selected candidate scored 0.6569 accuracy, 0.6554 macro F1, and 0.6554
weighted F1 on `multi_dev`. It was then evaluated on the shared official test
set (1,517 examples):

| Metric | Official test |
|---|---:|
| Accuracy | 0.6223 |
| Macro F1 | 0.6202 |
| Weighted F1 | 0.6203 |

The test confusion matrix is ordered `ACCEPTED`, `REJECTED`:
`[[528, 234], [339, 416]]`.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| ACCEPTED | 0.6090 | 0.6929 | 0.6483 | 762 |
| REJECTED | 0.6400 | 0.5510 | 0.5922 | 755 |

Non-stratified bootstrap 95% intervals are 0.5972–0.6467 for accuracy and
0.5953–0.6439 for macro F1 (2,000 resamples, seed 42). There were no ID or
casefolded/whitespace-normalized exact-text overlaps across train, validation,
and test, and no rows were dropped for missing text or labels.

This experiment does **not** justify replacing the app's existing
`cjpe_tfidf` default: its official-test accuracy and macro F1 are both lower
than the stored single-split baseline (0.6355 and 0.6312, respectively). The
multi-split training regime (32,305 train examples plus validation, versus
5,082 single-train examples) and validation sets differ, so the validation
scores are not an apples-to-apples comparison. The ILDC paper's reported
77.78% best ILDC_multi accuracy uses hierarchical XLNet+BiGRU and its own
protocol; this TF-IDF result is not directly comparable. The paper's result is
not surpassed.

The candidate checkpoint and metrics are kept separately at
`storage/checkpoints/prediction/cjpe_ildc_multi_best.joblib` and
`storage/experiment_results/cjpe_ildc_multi_best.json`. It is not selected by
the application configuration. To reproduce the experiment:

```powershell
python ml/scripts/train_cjpe_multi_experiment.py
```

## Multi-model validation comparison (research candidate, not app default)

To avoid assuming the prior unigram-SGD candidate was best, a compact
validation-first comparison was run on the official ILDC_multi splits. Eight
candidates varied word unigram/bigram features, character 3-4 grams, and
regularization across averaged SGD logistic loss and linear SVM. All
vectorizers were fit on `multi_train` only; model selection used `multi_dev`
macro F1, with accuracy as a tie-breaker. A majority-class baseline scored
0.5000 accuracy and 0.3333 macro F1 on the balanced validation split. No rows
were dropped and the train/dev exact-ID and normalized-text overlap checks
found zero duplicates.

| Validation candidate | Accuracy | Macro F1 |
|---|---:|---:|
| Word unigram SGD, alpha=1e-5 | 0.6569 | 0.6552 |
| Word unigram SGD, alpha=1e-4 | 0.6449 | 0.6399 |
| Word unigram+bigram SGD, alpha=1e-5 | 0.6700 | 0.6690 |
| **Word unigram+bigram SGD, alpha=1e-4 (selected)** | **0.6821** | **0.6795** |
| Word unigram+bigram LinearSVC, C=0.5 | 0.6730 | 0.6716 |
| Word unigram+bigram LinearSVC, C=1.0 | 0.6600 | 0.6583 |
| Character 3-4 gram SGD, alpha=1e-5 | 0.6157 | 0.6116 |
| Character 3-4 gram SGD, alpha=1e-4 | 0.6388 | 0.6312 |

After selection, the winning SGD candidate was refit on `multi_train +
multi_dev` and evaluated on the shared official test exactly once in this
experiment. Test accuracy was **0.6374**, macro F1 **0.6344**, and weighted F1
**0.6345**. Its test confusion matrix in label order `[REJECTED, ACCEPTED]` is
`[[414, 341], [209, 553]]`.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| REJECTED | 0.6645 | 0.5483 | 0.6009 | 755 |
| ACCEPTED | 0.6186 | 0.7257 | 0.6679 | 762 |

The non-stratified 95% bootstrap intervals are 0.6124-0.6612 for accuracy and
0.6090-0.6588 for macro F1 (2,000 resamples, seed 42). Compared with the
recorded single-split TF-IDF baseline, this candidate's point estimate is
about 0.20 percentage points higher in accuracy and 0.32 points higher in
macro F1; this is not a controlled comparison because it uses the much larger
ILDC_multi train+dev set. Its intervals overlap the earlier ILDC_multi
candidate's intervals, and the same test set has already appeared in prior
work. The validation-to-test macro-F1 drop is about 4.51 points. This is not
strong evidence of a robust improvement and does not justify replacing the
application default. The prior simpler ILDC_multi candidate scored 0.6223 test
accuracy / 0.6202 macro F1, so the new result is a modest retrospective point
estimate improvement within the same larger-data regime, not proof of
generalization.

The ILDC paper reports 77.78% accuracy and 77.79 macro F1 for its hierarchical
XLNet+BiGRU system. This sparse TF-IDF candidate remains roughly 14 percentage
points lower on both metrics, and the methods/protocols differ; it does not
surpass the paper. Full-judgment input remains retrospective and may include
outcome language.

The comparison model and full candidate results are kept separate from the
app model at `storage/checkpoints/prediction/cjpe_model_comparison_best.joblib`
and `storage/experiment_results/cjpe_model_comparison.json`. Reproduce with:

```powershell
python ml/scripts/compare_cjpe_models.py
```

The script refuses to overwrite these outputs; supply new `--model-out` and
`--metrics-out` paths for another run. The character-feature model comparison
is CPU-expensive because of full-text feature extraction; no paid compute is
used. The saved candidate follows the backend's existing vectorizer/model
checkpoint contract and can be requested explicitly as
`cjpe_model_comparison_best` (for example, set `PREDICTION_MODEL` to that value
or pass it as the prediction model name). The default remains `cjpe_tfidf`:
the measured point gain is small, not statistically established, and comes
from a different training regime. The candidate's SGD probabilities are
uncalibrated, as are the baseline's.

This describes the default decision at the time of this comparison. The later
`cjpe_strong_best` experiment documented at the top of this file is now the
application default; this candidate remains available for reproducibility.

## Data and validation diagnosis (test not scored)

`ml/scripts/diagnose_cjpe.py` records a read-only data audit, compares
validation candidates on one fixed ILDC_multi split, writes row-level
validation errors, tunes a descriptive threshold only on `multi_dev`, and
performs three-fold grouped cross-validation within `multi_train`. It reads
the shared test split only to verify ID/text overlap; it does not predict on
test or compute test metrics. Outputs are preserved in
`storage/experiment_results/cjpe_diagnostics.json` and
`storage/experiment_results/cjpe_text_integrity.json`.

The audit confirms the expected Hugging Face dataset, CJPE label mapping
(`REJECTED=0`, `ACCEPTED=1`), and row counts. Across the inspected splits there
were no null/blank text rows, null/invalid labels, replacement characters,
NUL bytes, or non-whitespace control characters. The 56-row expert split
provides a limited label-consistency check: the five annotators agree with the
dataset label on 49/56, 47/56, 51/56, 46/56, and 50/56 rows, respectively.
The strict majority of available expert labels agrees on 51/56 rows; expert
consensus was unanimous for 45, 4-of-5 for 8, and 3-of-5 for 3. This suggests
mostly consistent labels in this small annotated subset, not a general
label-accuracy estimate; five disagreements remain for adjudication.
`multi_train` is moderately imbalanced (18,920 REJECTED / 13,385 ACCEPTED);
both `multi_dev` and `test` are near balanced. It contains 642
exact-normalized-text duplicate groups (1,295 rows, 653 extra rows, max
multiplicity 3), with no conflicting labels. None of those duplicates cross
`multi_train`/`multi_dev`/`test`.

The Hugging Face builder passes `row["text"]` through unchanged; it does not
perform VICHARA-side text rewriting. The supplied corpus contains pervasive
malformed legal tokens that look like the substring `con`/`cou` was replaced
with `company`. For example, `companyrt` (likely “court”) appears 113,133
times across 16,074 `multi_train` judgments and 21,314 times across 993
`multi_dev` judgments; it appears 33,150 times in 1,507 test judgments.
`companytract` (likely “contract”) occurs 42,093 times in `multi_train`,
`companyld` (likely “could”) 112,048 times, `companystitution` (likely
“constitution”) 4,969 times, `companyviction` (likely “conviction”) 20,064
times, `companynected` (likely “connected”) 7,792 times, and `companyduct`
(likely “conduct”) 16,957 times. These counts establish serious source-text
corruption; they do not prove the intended replacement rule or that every
candidate reconstruction is correct. The responsible upstream preprocessing
stage is not yet identified.

On `multi_train` → `multi_dev`, a word unigram+bigram TF-IDF vocabulary fit on
training data only gave:

| Candidate | Validation accuracy | Macro F1 |
|---|---:|---:|
| Balanced Logistic Regression, C=1 | 0.6831 | 0.6826 |
| Unweighted Logistic Regression, C=1 | 0.6549 | 0.6356 |
| Balanced averaged SGD log-loss, alpha=1e-4 | 0.6821 | 0.6795 |
| Unweighted averaged SGD log-loss, alpha=1e-4 | 0.5936 | 0.5375 |

This shows class weighting has a substantial effect in this setup; it does not
establish that weighting is optimal for the paper's accuracy objective. The
best of the compared validation candidates was balanced Logistic Regression.
Its validation confusion matrix ordered `[REJECTED, ACCEPTED]` is
`[[359, 138], [177, 320]]`; it made 315 errors (138 REJECTED predicted
ACCEPTED, 177 ACCEPTED predicted REJECTED). Error rows, case IDs, text lengths,
probabilities, and short excerpts are in the diagnostics artifact. Accuracy
by length was 0.625 for <=512 words (16 rows), 0.6735 for 513–2,000 (291),
0.6931 for 2,001–5,000 (479), and 0.6779 above 5,000 words (208); no strong
length-only explanation is established.

Three-fold exact-text-grouped CV on `multi_train` for balanced averaged SGD
gave mean accuracy 0.6603 (SD 0.0034) and mean macro F1 0.6544 (SD 0.0042).
The grouped folds are materially lower than the single `multi_dev` result,
which reinforces that the validation score is optimistic or the splits differ
in difficulty; it does not identify which explanation dominates. Moving the
ACCEPTED probability threshold from 0.50 to 0.475 improved the same validation
set's balanced-SGD accuracy from 0.6821 to 0.6942 and macro F1 from 0.6795 to
0.6940. Since the threshold was selected on that validation set, this is a
tuning result, not an independent performance gain; it must not be evaluated
against the already-used test.

### Exact-token text-repair ablation

After tracing the available code, no VICHARA preprocessing rule was found
that creates the malformed `company...` tokens. The inspected IL-TUR dataset
builder yields the supplied `row["text"]` unchanged, so the corruption is
already present upstream of this repository; its original creation step could
not be located. A narrowly scoped ablation then compared raw text with a
case-insensitive, exact-whole-token replacement map for seven high-confidence
lexical hypotheses. The map was applied to train and validation in the same
way; no substring-wide replacement or other preprocessing changed.

| Same balanced Logistic Regression, C=1 | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Raw `multi_train` → `multi_dev` | 0.6831 | 0.6826 | 0.6826 |
| Exact-token repairs | 0.6962 | 0.6928 | 0.6928 |
| Repaired minus raw | +0.0131 | +0.0102 | +0.0102 |

Both arms used the same 50,000-feature word unigram/bigram TF-IDF and fixed
parameters; each vectorizer was fit on `multi_train` only. Repair changed
26,999/32,305 training documents (317,056 tokens) and all 994 validation
documents (30,573 tokens). The confusion matrix ordered
`[REJECTED, ACCEPTED]` changed from `[[359, 138], [177, 320]]` to
`[[398, 99], [203, 294]]`. This is 13 more correct validation predictions,
mostly from fewer REJECTED→ACCEPTED errors (138→99), but with more
ACCEPTED→REJECTED errors (177→203). REJECTED recall rose from 0.722 to 0.801;
ACCEPTED recall fell from 0.644 to 0.592. The point estimate supports a
possible lexical benefit, not a robust generalization gain: these are the
same `multi_dev` rows used for prior candidate comparisons, and the repair
mapping is an unverified hypothesis. The official test was neither loaded nor
scored, and no application/default model or corpus source was changed.

Complete per-class metrics and repair counts are in
`storage/experiment_results/cjpe_text_repair_ablation.json`. Reproduce with:

```powershell
python ml/scripts/evaluate_cjpe_text_repair.py
```

### Diagnosis and bounded next experiments

The strongest confirmed causes of the apparent gap are **protocol mismatch**
and **corrupted source text**: the app baseline uses 5,082 `single_train`
examples and TF-IDF, whereas the paper's 77.78% figure is for the larger
ILDC_multi regime and hierarchical XLNet+BiGRU; the VICHARA XLNet reconstruction
has not been trained. The single-split validation also overlaps test
completely. Text corruption is pervasive; the controlled exact-token ablation
shows a modest point improvement on `multi_dev`, with a clear per-class recall
tradeoff, but it does not yet establish how much corruption explains the
overall paper gap. Basic null/corrupt-byte checks pass; the expert-subset
consistency check is limited to 56 judgments, and near-duplicate/case-level
dependence remains unverified.

Before any app or model change, the next experiments should be isolated:

1. Keep the raw corpus as canonical until the upstream corruption source and
   replacement intent are verified. Test the fixed repair map in grouped CV
   within `multi_train` before considering any production integration; preserve
   the raw baseline and the observed per-class recall tradeoff.
2. Evaluate parameters and class weighting using grouped CV on training data
   plus `multi_dev`; select thresholds on validation only.
   Preserve per-case validation errors and review the five expert-disagreement
   cases plus error samples for systematic text/label problems.
3. Verify the BiGRU/window implementation against the authors' released code
   and only run the full hierarchical model on free GPU after a memory pilot.
   No official-test score should be used for further tuning; the shared test
   is already repeatedly evaluated.

At the time of these diagnostics, no repair, threshold, checkpoint, or
application-default change had been made. The later strong sparse checkpoint
is documented above; it does not apply the heuristic repair map.
Reproduce the data diagnostics with:

```powershell
python ml/scripts/diagnose_cjpe.py
python ml/scripts/diagnose_cjpe.py --quality-only --output storage/experiment_results/cjpe_text_integrity.json
```

Both stored experiments use full judgment text and are retrospective
classifiers. Their output probabilities are not calibrated legal confidence
estimates. The official test set is shared with earlier baseline and paper
evaluations; it was not used for candidate selection. An earlier preliminary
Logistic Regression run computed test predictions but failed while serializing
its result metadata; those unpersisted metrics were discarded and were not
used to select the final candidate.

## Paper-method XLNet+BiGRU reconstruction (not yet benchmarked)

The earlier four-chunk, attention-based prototype was not faithful to the
paper's best system and has been replaced. The current pipeline follows the
released methodology in two stages:

1. Fine-tune `xlnet-base-cased` on each judgment's final 512-token window.
   Defaults follow the authors' ILDC_multi notebook: seed 21, AdamW learning
   rate `2e-6`, batch size 6, 3 epochs, and 1,000 warm-up steps. This project
   selects the encoder checkpoint by validation macro F1 and uses early
   stopping.
2. Tokenize up to the final 10,000 document tokens into 512-token XLNet windows.
   Each window contains up to 510 content tokens plus XLNet's two special
   tokens; windows advance by 410 content tokens, giving the authors' 100-token
   overlap. Extract the final-layer representation at XLNet's final CLS token
   for every window, then train a two-layer bidirectional GRU (100 units per
   direction, 30-unit ReLU dense layer) over the complete ordered sequence.
   The reported 77.78% architecture is the no-attention BiGRU variant, so this
   reconstruction intentionally has no attention layer.

The approach matches the architecture and windowing of the authors' released
[ILDC_multi XLNet trainer](https://github.com/Exploration-Lab/CJPE/blob/main/Models/transformers/trained_on_multi/XLNet_training_notebook.ipynb),
[window-embedding extractor](https://github.com/Exploration-Lab/CJPE/blob/main/Models/transformers/concatenated/concat_XLNet_embeddings_maker.ipynb),
and [BiGRU implementation](https://github.com/Exploration-Lab/CJPE/blob/main/Models/Sequential_Models/BIGRU_final.ipynb).
It is a reproducible reconstruction, not a claim of bit-for-bit reproduction:
checkpoint files, some optimizer/runtime details, and author seeds are not
available here. Validation macro F1 selects both stages; the shared official
test is read once after selection and is never used for tuning. The app
currently uses the newer CPU-feasible `cjpe_strong_best` sparse model; this
transformer reconstruction has not been trained or selected for deployment.

### Free-runtime preparation, checkpoints, and cache

The training program runs only when CUDA is available. It never submits jobs,
provisions cloud hardware, or requests paid services. Use a free Colab or
Kaggle GPU runtime and store `--output-dir` on persistent storage (for example,
mounted Google Drive in Colab). The free Hugging Face dataset is retrieved with
`revision="script"` and `trust_remote_code=True`; access to the dataset does
not create GPU compute.

Start with the balanced, test-free runtime/memory pilot:

```bash
python ml/scripts/train_cjpe_xlnet.py --pilot --mixed-precision --output-dir /content/drive/MyDrive/cjpe-xlnet
```

In Colab, mount Drive first and make sure this project and its Python
dependencies are available in the runtime. In Kaggle, enable the free GPU
accelerator and internet access, make the project available as notebook input,
and choose a persistent output location. Inspect
`pilot/pilot_metrics.json` for stage timings and peak allocated GPU memory.
Pilot scores are from a tiny balanced subset and are not benchmark results.

After confirming the pilot fits the selected free runtime, run the full
validation-selected training:

```bash
python ml/scripts/train_cjpe_xlnet.py --mixed-precision --output-dir /content/drive/MyDrive/cjpe-xlnet
```

If a runtime disconnects, rerun with the same arguments and `--resume`.
Encoder optimizer/scheduler/scaler state is saved after every epoch; BiGRU
optimizer state is saved after every epoch; embedding extraction checkpoints
progress every 128 documents. The float16 `.npy` embedding cache has split,
dataset-text, and selected-encoder fingerprints and is reused only when those
match. Use a new output/cache directory for a different configuration. The
pilot writes under `pilot/` and does not iterate over the official test split.
Only a completed full run writes
`storage/experiment_results/cjpe_xlnet_hierarchical.json`.

The explainer uses the matching sliding windows and reports leave-one-window-
out sensitivity. This is the first chunk-occlusion stage only; the paper also
performs sentence-level occlusion inside positive windows, which is not yet
implemented in this CLI. Neither form is a causal explanation, legal rationale,
or substitute for expert review.

Run local architecture/windowing checks with:

```powershell
python ml/scripts/train_cjpe_xlnet.py --smoke-test
```

Current status: PyTorch is CPU-only (`2.14.1+cpu`), CUDA device count is zero,
and no XLNet checkpoint is cached locally. Therefore the CUDA pilot and full
training have **not** run; there are no XLNet+BiGRU benchmark metrics yet.
The best recorded local ILDC_multi TF-IDF result remains 0.6223 test accuracy
and 0.6202 test macro F1, below the paper's 0.7778 accuracy. The test set is
shared with prior evaluations, and the paper's score and this project's
metrics are not a fresh independent comparison. No performance gain or
benchmark crossing is claimed. The app remains on its original baseline until
measured validation and test evidence justifies a change.
