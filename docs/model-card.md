# Model card: CloudGuard AI

## Purpose
An educational demo of a predictive maintenance workflow: sensor readings in, failure
class + probability out. It is **not validated for real industrial use**.

## Data
UCI AI4I 2020 Predictive Maintenance Dataset: 10,000 rows, **synthetic**. Labels follow
documented rules, so high scores here do **not** prove real-world performance.

## Inputs and target
- Features: Type (L/M/H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min].
- Target: Machine failure (0 or 1). Failures are rare (a few percent of rows).
- Excluded on purpose: UDI, Product ID (identifiers) and TWF, HDF, PWF, OSF, RNF (failure causes, which would leak the answer).

## Model
scikit-learn pipeline: one-hot encoding for Type, standard scaling for numbers, then a
Random Forest with class weighting for the rare failure class.

## Evaluation
Stratified 80/20 split, plus 5-fold cross-validation on the training part. Reported metrics:
precision, recall, F1, PR-AUC, ROC-AUC and the confusion matrix. Accuracy alone is never
used because predicting "no failure" every time already scores very high on rare failures.
Exact numbers are written to `ml/models/metadata.json` each time you train.

## Decision threshold
The API labels a reading "Machine failure" when the failure probability is at or above
`DECISION_THRESHOLD` (default 0.5). Lowering it catches more failures but raises false alarms.

## Limits
- Trained on synthetic data only.
- No claim is made about how far in advance a failure can be warned.
- Inputs outside the training range still get an answer, but the API adds a warning.
