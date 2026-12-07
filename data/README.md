# Data folder

Put the dataset file here as `data/ai4i2020.csv`. This folder's contents are git-ignored
(except this README), so the CSV is never committed.

Dataset: UCI "AI4I 2020 Predictive Maintenance Dataset" (10,000 rows).
Search for it on archive.ics.uci.edu (dataset page believed to be
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset , unverified).
Download the zip, extract it, and rename/copy the CSV to `ai4i2020.csv`.

Important facts:
- The data is SYNTHETIC. The failure labels follow documented rules, so very high scores
  do NOT prove the model works on real machines.
- Columns used as features: Type, Air temperature [K], Process temperature [K],
  Rotational speed [rpm], Torque [Nm], Tool wear [min].
- Target: Machine failure.
- Columns excluded on purpose (leakage or useless): UDI, Product ID, TWF, HDF, PWF, OSF, RNF.
  TWF/HDF/PWF/OSF/RNF are the failure *causes*; they are basically the answer, so using
  them would make the model cheat.
