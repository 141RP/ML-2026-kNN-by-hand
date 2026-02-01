# ML-2026-kNN-by-hand — Breast Cancer Classification

This is a **k-Nearest Neighbors (k-NN) classification project implemented entirely from scratch**.  
The purpose of this project is to understand how k-NN works internally, including distance calculations, feature standardization, majority voting, and performance evaluation, without using machine learning libraries.

## What it does
- Loads a breast cancer dataset from CSV files
- Standardizes numeric features
- Computes Euclidean distance manually using NumPy
- Classifies samples using k-Nearest Neighbors
- Evaluates performance using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
- Supports:
  - A single train/test evaluation
  - Full 5-fold cross validation

## Files
- `k_folding.py` — Splits the dataset into 5 folds and generates training/validation CSV files.
- `main.py` — Runs k-NN classification across all 5 folds and prints evaluation metrics for each fold.
- `single_test.py` — Runs k-NN classification on a single training/testing CSV pair.
- `Data/` — Directory containing generated training and validation CSV files.

## How to run
Install dependencies:
```bash
pip install numpy pandas
python k_folding.py
python main.py
python single_test.py

```
## Additional notes

- Feature standardization is performed independently on the training and testing sets. This is intentional for the assignment, although it is not considered best practice in real-world machine learning workflows.
- Ties in k-NN voting are resolved recursively by reducing the value of k until a classification decision is reached.
  - Using an odd value of k is recommended to reduce the likelihood of ties.