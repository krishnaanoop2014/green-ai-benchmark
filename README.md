# Energy-accuracy benchmark (CodeCarbon): tabular, vision, text

Code and data for "An Empirical Benchmark of Accuracy-Energy Trade-offs Across Machine Learning Tasks" (Krishna Anoop, I-Shou University).

## Protocol
- 44 configurations x 5 seeds = 220 training runs on one Tesla T4 (Kaggle), energy measured with CodeCarbon 3.3.3 (machine mode, 1 s sampling).
- Tasks: CoverType (random forest, histogram gradient boosting, logistic regression), CIFAR-10 (ResNet-18 at widths 1.0/0.5/0.25), AG News (BERT-mini, DistilBERT, BERT-base).
- Per-seed stratified train/validation/test splits. Configurations and thresholds (E90/E95/E99, knee) are chosen on validation accuracy; test accuracy is only reported.
- Runs shorter than 5 s are repeated as a batch and energy is divided by the number of repetitions (column `reps`).
- Idle power baseline measured at start, after GPU use and at end of the session.
- Hyper-parameters are fixed across budgets (see notebook CONFIG cell).

## Contents
- `green_ai_benchmark_v2.ipynb`: the full benchmark (resumable; writes `runs.jsonl`).
- `results/raw_runs.csv`: one row per run. `results/config_table.csv`: per-configuration summary (Appendix A).
- `results/dr_*.csv`: diminishing-returns tables (validation, test, net-of-idle, chance-adjusted, long runs only).
- `results/marginal_cost.csv`, `results/rq3.csv`, `results/idle_log.csv`, `results/holm_comparisons.csv`.
- `figures/`: Fig. 1-3. `figs.py`, `fig3.py`: regenerate figures from `results/config_table.csv`. `stats2.py`: Welch tests with Holm correction from `raw_runs.csv`.

## Reproduce
1. Run the notebook on a GPU machine (about 3 hours on a T4). Datasets download automatically (CoverType via scikit-learn, CIFAR-10 via torchvision, AG News via Hugging Face `fancyzhx/ag_news`).
2. Copy the generated CSVs into `results/` and run `python figs.py; python fig3.py; python stats2.py`.

## Known limitation
The host exposes two T4 GPUs; the program used only the first, but CodeCarbon lists both and it is not confirmed that the second was excluded from GPU energy accounting. See the paper's Limitations.

## License / citation
Add a licence (e.g. MIT for code, CC-BY for data) and the Zenodo DOI after the first GitHub release.
