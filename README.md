# Telco Customer Churn — ANN (TensorFlow)

**Goal:** Predict customer churn on the Telco Customer Churn dataset using a feed-forward neural network.

## Data
- **Source:** Kaggle — *Telco Customer Churn*.
- **File path expected:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Preprocessing:** `TotalCharges` coerced to numeric + median impute; one-hot encode categoricals; scale numerics.
- **No leakage:** transformers fit on **train** only.
- **Split:** 70/15/15 (train/val/test), stratified by `Churn`.

## Model
- **MLP:** 320 → 160 → 80 → 32 (BatchNorm + ReLU; Dropout: 0.20/0.15/0.10/0.0; L2=1e-4).
- **Training:** AdamW (lr=1e-3, weight_decay=1e-4), class weights for imbalance, ReduceLROnPlateau + EarlyStopping monitoring `val_auc`.
- **Metric:** ROC-AUC (primary).

## Results (Test)
- **ROC-AUC:** **0.844352** (fixed seed = 42; see terminal screenshot and `telco_preds_test.npz`)
- Metrics at threshold 0.5 are printed in the run log; primary model selection was based on ROC-AUC due to class imbalance.

## Reproducibility
- Python **3.11**; random seed fixed to **42**.
- CPU run; no GPU required.

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Place the CSV here:
# data/WA_Fn-UseC_-Telco-Customer-Churn.csv

python ann.py
