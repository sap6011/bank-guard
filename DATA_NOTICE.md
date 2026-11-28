# Data notice

The demo bundle (`bundle.npz`, published with the `model-v1` release) contains data
from the IBM Transactions for Anti Money Laundering (AML) dataset, HI-Small variant,
published by IBM: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

The data is licensed under the Community Data License Agreement, Sharing, version 1.0
(CDLA-Sharing-1.0). The bundle is published under the same agreement, whose full text
is in `LICENSES/CDLA-Sharing-1.0.txt` and at https://cdla.dev/sharing-1-0/.

Changes made: the bundle holds a selection of 4,256 transfers from 9 to 10 September
2022, the past transfers of their accounts, and values derived from them (model input
features, transaction histories, labels by laundering group, and model scores). It was
produced by `scripts/build_demo_bundle.py` in this repository.

The data is synthetic and describes no real people, accounts or banks. It comes with
the paper by Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money
Laundering Models" (NeurIPS 2023 Datasets and Benchmarks).