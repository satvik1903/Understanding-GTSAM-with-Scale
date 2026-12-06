"""
Where every result of the project is written (one place, imported by all step2_scale scripts).

results/  (Approach 1 of the scaling study)
├── README.md                     overview of all five steps
├── approach1_presentation.pptx
├── 1_datasets/                   Approach 1, step 1: growing synthetic datasets
├── 2_chordal_init/               step 2: chordal initialization (+ saved starts in starts/)
├── 3_baseline/                   step 3: existing solver (GN + sparse Cholesky) benchmark
├── 4_solver_comparison/          step 4: direct vs PCG runs (runs.csv, logs/, histories/)
└── 5_analysis/                   step 5: per-shape plots and the size analysis
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
PAPER = REPO / "step1_reproduce" / "results"      # project Step 1 (paper reproduction)
DATASETS = RESULTS / "1_datasets"
INIT = RESULTS / "2_chordal_init"
STARTS = INIT / "starts"
BASELINE = RESULTS / "3_baseline"
SOLVERS = RESULTS / "4_solver_comparison"
ANALYSIS = RESULTS / "5_analysis"
OLD = REPO / "step2_scale" / "old_results"       # superseded first pipeline
