# X5 baseline comparison with CausalPFN Table 7

CausalPFN scored **0.734840** on full X5, compared with **0.746** in the paper. DA Learner ranked first in this run. S Learner ranked first in Table 7. The reason for the ranking difference remains unresolved. [Paper, Table 7](https://arxiv.org/html/2506.07918v2#A4.T7)

## Normalized Qini

Each run score pools held-out predictions from five folds and divides the method's Qini by the best pooled Qini on the same dataset. The paper column refers to full X5. The CSV contains the full-precision run scores and their differences from the published values. [Full X5 comparison CSV](x5_full_vs_paper.csv)

| Method | X5 subset (50,000 rows) | Full X5 (200,039 rows) | Paper Table 7 |
|---|---:|---:|---:|
| CausalPFN | 0.920726 | 0.734840 | 0.746 |
| T Learner | 0.873791 | 0.772252 | 0.953 |
| S Learner | 0.751566 | 0.720759 | 1.000 |
| X Learner | 0.975939 | 0.975846 | 0.965 |
| DA Learner | 1.000000 | 1.000000 | 0.969 |
| Forest DR Learner | 0.969269 | 0.921563 | — |

The saved comparison contains no Table 7 reference value for Forest DR Learner.

## Run details

All 60 folds completed on November 23, 2026, with seed 82718 and hyperparameter tuning disabled. The run used only the two X5 datasets. A separate NumPy calculation reproduced the saved scores from the fold checkpoints.

The runner uses the authors' source at commit `5b55b207fdc1e8443df5949b483627bfa7cf990e`. Its default paths reflect the original experiment workspace. To run it from this repository, pass the pinned source checkout with `--repo`, the X5 input directory with `--data`, the model checkpoint with `--weights`, and a results directory with `--output`. [Verified runner](reproduce_causalpfn_x5.py)
