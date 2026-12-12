# IL-TUR Dataset Documentation

VICHARA can use `Exploration-Lab/IL-TUR` for the CJPE, bail, and legal
translation benchmarks:

- `bail`: Hindi bail prediction.
- `cjpe`: court judgment prediction and explanation.
- `lmt`: English-to-Indic legal translation.

## Authentication

The repository may require a valid Hugging Face account, license acceptance, or
gated-access approval:

```powershell
hf auth login
```

Or set `HF_TOKEN` through the environment. Never commit the token.

## Audit

```powershell
python ml/scripts/audit_iltur.py --configs bail cjpe lmt
```

The audit records actual split sizes, columns, and missing values. It does not
assume field names or invent labels.

The dataset card specifies `revision="script"` and a custom dataset builder.
The loader consequently uses `trust_remote_code=True`, after the user explicitly
authorized executing that repository code.

## CJPE baseline

```powershell
python ml/scripts/train_cjpe_baseline.py
```

The baseline uses TF-IDF unigram/bigram features and balanced Logistic
Regression. Official CJPE splits are used when present. No accuracy or checkpoint
is treated as valid unless the script completes against loaded data.

The CJPE `text` field is a complete judgment and may contain outcome language.
This is a retrospective benchmark, not an early prediction from facts available
before the court's decision. The classifier output is not calibrated.

The dataset is licensed CC-BY-NC-SA-4.0 as indicated by its Hugging Face card;
confirm the dataset terms before using data or derived artifacts beyond
non-commercial research.
