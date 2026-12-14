# BERT vs RoBERTa for Paraphrase Detection (GLUE MRPC)

> Fine-tunes `bert-base-uncased` and `roberta-base` under identical settings, then goes past the leaderboard number: significance testing, seed stability, calibration, robustness, and an adversarial out-of-domain test that exposes a word-overlap shortcut in both models.

![Test metrics](figures/test_metrics.png)

---

## Setup

| Item | Value |
|---|---|
| Task | Sentence-pair classification: are the two sentences paraphrases? |
| Data | GLUE MRPC — 3,668 train / 408 validation / 1,725 test pairs (~67% positive) |
| Models | `bert-base-uncased` (109M params), `roberta-base` (125M params) |
| Fine-tuning | Identical for both: 3 epochs, lr 2e-5, batch 16, max length 128, 10% linear warm-up, weight decay 0.01, fp16 |
| Protocol | Fixed 3 epochs, final model kept — no checkpoint picking, so validation and test both stay clean held-out sets |
| Positive class | `equivalent` (label 1), GLUE convention |

---

## Results

**Test set, seed 42**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority class | 66.49 | 66.49 | 100.00 | 79.87 |
| BERT | 85.39 | 87.39 | 91.19 | 89.25 |
| **RoBERTa** | **87.19** | **88.26** | **93.11** | **90.62** |

**Is the gap real?**

| Check | Result |
|---|---|
| McNemar exact test, test set | RoBERTa wins 116 vs 85 disagreements, **p = 0.034** (significant) |
| McNemar, validation (408 pairs) | p = 0.76 (too small to separate them) |
| 3 seeds (42, 7, 123), test F1 | RoBERTa 90.45 ± 0.19 vs BERT 87.66 ± 1.49 — every RoBERTa run beats every BERT run |
| Seed stability, test accuracy std | RoBERTa 0.18 vs BERT 2.00 |
| Ranking quality (validation ROC-AUC) | RoBERTa 0.944 vs BERT 0.927 |

**Beyond accuracy (validation set)**

| Analysis | BERT | RoBERTa | Takeaway |
|---|---|---|---|
| Accuracy vs lexical baselines (TF-IDF threshold 68.6%, overlap LogReg 73.8%) | 87.25% | 87.99% | Transformers add 13–14 points over surface overlap |
| Calibration ECE (before → after temperature scaling) | 0.077 → 0.012 (T = 1.64) | 0.090 → 0.022 (T = 2.02) | Both over-confident; one scalar fixes most of it, accuracy unchanged |
| Typos in sentence 2 (accuracy / flip rate) | 82.84% / 8.3% | 87.25% / 3.2% | Byte-level BPE degrades more gracefully than WordPiece |
| Swapped sentence order (flip rate) | 8.6% | 6.9% | Both learned an order-dependent function for a symmetric task |
| Ensemble of both (avg. probabilities) | — | — | 88.97% acc, 0.922 F1: net +4 pairs over RoBERTa at 2× inference cost |

![Robustness](figures/robustness.png)

---

## The finding that matters: a word-overlap shortcut

| Evidence | What it shows |
|---|---|
| Custom pairs | Both models get 5/8. Both fail the same three — number change, negation, role swap — at P(equivalent) ≥ 0.99 |
| Accuracy vs overlap | On non-paraphrases, BERT falls from 95.2% (low overlap) to 50.0% (overlap > 0.6) |
| Occlusion | Removing "not" barely moves either model; RoBERTa's number-change decision rests on the shared "$42" |
| **PAWS (adversarial, not trained on)** | Both predict "equivalent" for 99.6–99.9% of pairs. Accuracy 44.2% / 44.4% — **below** the 55.6% of always answering "not equivalent", and identical to the overlap-only LogReg |

RoBERTa's larger pretraining does not fix this, because the shortcut comes from the MRPC fine-tuning data. Training with high-overlap negatives (e.g. PAWS) is the fix.

---

## Run it

Designed for Google Colab with a T4 GPU (Runtime → Change runtime type → T4 GPU). Full run including the extra seeds: ~25 minutes.

```bash
pip install -r requirements.txt
jupyter notebook bert_vs_roberta_mrpc_paraphrase.ipynb
```

Outputs are saved in the notebook, so it reads on GitHub without running. Running it writes `outputs/` (all tables + `summary.json`) and `saved_models/` (both fine-tuned models, reloadable with `from_pretrained`).

## Notebook map

| Section | Content |
|---|---|
| 1–3 | Setup, data exploration, how each tokenizer encodes a pair (WordPiece vs byte-level BPE) |
| 4 | Fine-tuning pipeline and training curves |
| 5 | Test metrics, confusion matrices, McNemar test, multi-seed variation |
| 6 | Custom probe pairs |
| 7 | Error analysis by overlap, length, numbers; agreement; most confident mistakes |
| 8 | Baselines, ensemble, ROC/PR + CV threshold tuning, calibration, robustness, PAWS, occlusion, speed/size |
| 9 | Conclusions and references |

**References:** Devlin et al. (2019) BERT; Liu et al. (2019) RoBERTa; Wang et al. (2019) GLUE; Dolan & Brockett (2005) MRPC; Zhang et al. (2019) PAWS; Guo et al. (2017) calibration; Wolf et al. (2020) Transformers.

---

## Author

**Bhrugu Vyas**
Senior Quant Analytics Associate (AVP), Fraud Analytics — JPMorgan Chase | M.Tech AI/ML — BITS Pilani

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/bhruguvyas/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/bhruguvyas)
