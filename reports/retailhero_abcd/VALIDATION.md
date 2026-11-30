# X5 fixed-formula validation

Both hosts used 20,000 training customers (9,896 SMS and 10,104 controls) and 20,004 validation customers (9,998 SMS and 10,006 controls). The validation endpoint is incremental buyers per 1,000 SMS among the highest ranked 30%. PTONet values average the three registered seeds.

| Host | Configuration | Validation value | Gain vs baseline | Seed SD | Runtime sum, s | GPU time, s | Peak RSS, GiB | Peak GPU reserved, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CausalPFN | Baseline | 70.06 | +0.00 | — | 128.5 | 128.2 | 3.56 | 0.17 |
| CausalPFN | Fixed formulas | 55.94 | -14.12 | — | 129.2 | 129.0 | 3.91 | 0.19 |
| PTONet | Baseline | 79.03 | +0.00 | 4.95 | 22.2 | 0.0 | 0.51 | 0.00 |
| PTONet | Fixed formulas | 70.46 | -8.57 | 3.18 | 20.0 | 0.0 | 0.53 | 0.00 |
