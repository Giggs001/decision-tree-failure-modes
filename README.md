# Multi-Class Decision Tree Failure-Mode & Monte Carlo Study

An empirical audit of 6-class (A-F) `scikit-learn` Decision Tree classifiers trained on `N = 1,000` student exam records. Rather than stopping at headline accuracy, the notebook inspects confusion matrices, tree splits, depth sweeps, repeated random sub-sampling, and feature ablations to diagnose why shallow and demographics-only trees fail on minority grade classes.

## Study Questions and Findings

The notebook (`decision_tree_failure_mode_audit.ipynb`) tests five questions across two feature regimes: demographic variables alone (`gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`) and demographics paired with scores from the other two exam subjects.

1. **Majority-class collapse at shallow depth (`max_depth=3`, Math, demographics only):**
   - Headline test accuracy is `0.38` (38% vs. ~17% random 6-class baseline).
   - The confusion matrix shows predictions restricted strictly to grades `A` and `B`, with `0%` recall across grades `C`, `D`, `E`, and `F` (`0/11` failing students detected).
   - Visualizing the fitted tree confirms `lunch <= 0.5` is the root split and every leaf node resolves to a majority of `A` or `B`.

2. **Hyperparameter depth sweep (`max_depth` 1 to 19, Math, demographics only):**
   - Test accuracy peaks at `0.39` at `max_depth=7`, compared with `0.36` at depth 1 and `0.38` at depths 2, 3, 5, and 6.
   - Beyond depth 7 (depths 8 through 19), test accuracy drops and plateaus at `0.34` due to overfitting on demographic noise.

3. **50-seed Monte Carlo cross-validation (`max_depth=7`, Math, demographics only):**
   - Across 50 random 80/20 splits (`random_state` 1 through 50), mean test accuracy is `0.38` with a sample standard deviation of `0.0318` and a standard error of `0.004501`.
   - The 95% interval (`mean +/- 1.96 * s`) spans `[0.3189, 0.4437]`.
   - A histogram with a Kernel Density Estimate (KDE) overlay shows scores ranging from `0.305` to `0.445` with a bimodal shape (peaks around `0.35` and `0.40-0.41`), indicating sensitivity to test-split composition.

4. **Headline accuracy inflation across subjects (demographics only, `max_depth=7`):**
   - Switching the target from Math to Reading and Writing raises headline accuracy from `0.38` (Math baseline) to `0.48` (Reading) and `0.47` (Writing).
   - Confusion matrices show this gain comes from a shift in class balance (more students scoring `A` in literacy subjects) rather than better minority-class discrimination: the Reading model predicts grade `A` for 153 of 200 test samples and records `0/8` recall on grade `F`; the Writing model predicts `A` for 129 of 200 samples and also records `0/8` recall on grade `F`.

5. **Cross-subject feature ablations (`max_depth=7`, demographics + two other subject scores):**
   - **Math** (given Reading + Writing + demographics): accuracy rises to `0.56`, recovering `7/11` failing (`F`) students.
   - **Reading** (given Math + Writing + demographics): accuracy rises to `0.69`, recovering `100%` (`8/8`) of failing (`F`) students.
   - **Writing** (given Math + Reading + demographics): accuracy reaches `0.73` and recovers `100%` (`8/8`) of failing (`F`) students, though intermediate grade `D` (`0/6`) remains difficult to separate from adjacent `C` and `E` bands.

## Repository Layout

```text
.
├── data/
│   └── .gitkeep
├── decision_tree_failure_mode_audit.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset Attribution

This study uses the **Students Performance in Exams** dataset (`StudentsPerformance.csv`, 1,000 rows, 8 columns), originally published on Kaggle:

- Kaggle dataset: `spscientist/students-performance-in-exams` (https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

The CSV file is not tracked in this repository. Download `StudentsPerformance.csv` from Kaggle and place it at `data/StudentsPerformance.csv` (or set the `STUDENTS_CSV` environment variable to its path). The notebook checks `STUDENTS_CSV` and `data/StudentsPerformance.csv` first, and falls back to `/kaggle/input/students-performance-in-exams/StudentsPerformance.csv`.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the dataset at `data/StudentsPerformance.csv`, then open and run the notebook:

```bash
jupyter notebook decision_tree_failure_mode_audit.ipynb
```

All pre-rendered confusion matrices, decision tree diagrams, and KDE plots are preserved in the notebook for direct viewing on GitHub without re-execution.

## License

MIT License. See [LICENSE](LICENSE).
