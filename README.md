# Bank Churn Prediction with Neural Networks

Can a neural network spot which bank customers are about to leave? This
project builds and compares six feed-forward neural network variants to
predict whether a customer will exit the bank within six months, and looks at
what drives churn in the data.

Originally completed in 2025 as the Introduction to Neural Networks (INN)
project in the Great Learning / UT Austin AIML program.

## Data

`data/bank_churn.csv` — 10,000 customer records, no missing values, with a
20.4% churn rate (`Exited = 1`). Features: credit score, geography
(France/Spain/Germany), gender, age, tenure, balance, number of products,
credit-card ownership, active-member status, and estimated salary.

The original course file also contained `RowNumber`, `CustomerId`, and
`Surname` columns. Those identifiers are **removed** from the published CSV;
they were never used as model features. The dataset closely matches the
widely circulated Kaggle bank-customer-churn dataset and appears to be
synthetic/course-provided rather than real customer records, but its original
license should be confirmed before redistribution.

Exploratory findings: churn is higher among older customers, customers in
Germany, inactive members, customers holding fewer products, and (as a
proportion) female customers. Credit score, tenure, balance, and salary show
little separation between churners and non-churners.

## Approach

- One-hot encode `Geography` and `Gender` (drop-first), giving 11 features.
- Stratified split into train / validation / test (6,400 / 1,600 / 2,000).
- Standardize the five continuous features (`CreditScore`, `Age`, `Tenure`,
  `Balance`, `EstimatedSalary`) with a scaler fit on the training set only.
- **Recall on the churn class is the primary metric**: failing to flag a
  customer who then leaves (a false negative) costs more than a false alarm,
  and accuracy is misleading at a 20% churn rate.
- Six Keras `Sequential` networks, all trained for 100 epochs (batch size 32,
  binary cross-entropy, sigmoid output, 0.5 decision threshold):
  1. SGD optimizer (64→32 hidden units)
  2. Adam optimizer (64→32)
  3. Adam + dropout (32→16→8→4, dropout 0.2/0.1)
  4. SMOTE-balanced training data + SGD (64→16→8)
  5. SMOTE + Adam (64→32→16)
  6. SMOTE + Adam + dropout (64→32→8, dropout 0.2)
  
  SMOTE is applied to the training set only, after splitting and scaling.

## Results

Validation-set performance from the original run (churn-class precision and
recall; 1,600 validation records):

| Model | Val accuracy | Val precision (churn) | Val recall (churn) |
|---|---|---|---|
| NN with SGD | — | — | 0.227 |
| NN with Adam | 0.84 | 0.69 | 0.426 |
| NN with Adam + dropout | 0.85 | 0.74 | 0.402 |
| NN with SMOTE + SGD | 0.72 | 0.39 | **0.709** |
| NN with SMOTE + Adam | 0.79 | 0.49 | 0.525 |
| NN with SMOTE + Adam + dropout | 0.81 | 0.52 | 0.656 |

Balancing the training data with SMOTE is what moves recall: the best
validation recall (0.709, SMOTE + SGD) catches roughly seven in ten churners,
at the cost of more false alarms (precision 0.39). The plain Adam model is
more conservative — higher precision, but it misses over half of churners.

On the held-out test set (2,000 records), the notebook evaluates the plain
Adam model: **accuracy 0.85, churn precision 0.70, churn recall 0.47,
churn F1 0.57**.

### Verified re-run (2026-12-31, Python 3.12, CPU)

The notebook was re-executed end to end with the pinned `requirements.txt`
(TensorFlow 2.18) in about 6 minutes on a 4-core CPU. Validation churn
recall reproduced the same ranking: SGD 0.172, Adam 0.509, Adam + dropout
0.457, SMOTE + SGD **0.696** (precision 0.37, accuracy 0.70), SMOTE + Adam
0.561, SMOTE + Adam + dropout 0.675. The plain-Adam test evaluation gave
**accuracy 0.84, churn precision 0.63, churn recall 0.52, churn F1 0.57** —
close to the original run; small differences are expected from library and
hardware changes.

> Note on model selection: the notebook's written conclusion recommends the
> SMOTE + Adam + dropout model, while the highest validation recall actually
> came from SMOTE + SGD, and the final test-set evaluation uses the plain
> Adam model. Reconciling which model to present as "final" — and evaluating
> that model on the test set — is a worthwhile follow-up before treating
> these numbers as a deployment claim.

## How to run

Requires Python 3.10–3.12. Verified on Python 3.12 with the pinned
requirements (on CPU-only machines `tensorflow-cpu==2.18.0` is a smaller
equivalent install).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab bank_churn_neural_network.ipynb
```

Run the notebook from the repository root so the relative path
`data/bank_churn.csv` resolves. It trains six networks for 100 epochs each;
this took about 6 minutes on a 4-core CPU in verification and faster on GPU. Seeds are fixed in the
notebook, but exact metrics can still vary slightly by hardware and library
build.

## Repository layout

```
bank_churn_neural_network.ipynb   # EDA, preprocessing, six models, evaluation
data/bank_churn.csv               # anonymized dataset (identifiers removed)
requirements.txt                  # pinned dependencies (verified 2026-12-31)
```

## License

MIT — see [LICENSE](LICENSE). The dataset in `data/` is not covered by this license; its original license should be confirmed before redistribution.
