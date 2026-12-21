# Forest Cover Type Prediction using an ANN

A neural network that predicts which of seven forest cover types grows on a patch of land, using only cartographic measurements.

## Results

Test set: 116,203 rows never used in training (figures from the notebook run).

| Metric | Value |
|---|---|
| Accuracy | 88.41% |
| Loss | 0.292 |
| Weighted F1 | 0.883 |
| Macro F1 | 0.82 |

Recall is lowest for the rare classes Aspen (0.58) and Cottonwood/Willow (0.65).

## Dataset

[UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype) (Blackard, 1998, CC BY 4.0): 581,012 rows, 54 features, no missing values.

- 10 numeric features: elevation, aspect, slope, distances and hillshade
- 4 wilderness area columns (one-hot)
- 40 soil type columns (one-hot)

Classes: 1 Spruce/Fir, 2 Lodgepole Pine, 3 Ponderosa Pine, 4 Cottonwood/Willow, 5 Aspen, 6 Douglas-fir, 7 Krummholz. The model outputs 0–6, so add 1 to get the class number.

## Model

```
Input (54) → Dense 128 ReLU → Dropout 0.3 → Dense 64 ReLU → Dropout 0.2
           → Dense 32 ReLU → Dense 7 Softmax
```

17,607 trainable parameters.

## Training setup

- Stratified 80/20 train-test split, `random_state=42`
- `StandardScaler` fitted on the training data only
- Adam (learning rate 0.001), sparse categorical cross-entropy
- Batch size 256, up to 200 epochs, 15% validation split
- Early stopping (patience 5) and learning rate reduction (factor 0.5, patience 3, minimum 0.00001)

## Files

| File | Description |
|---|---|
| `forest-cover-ann.ipynb` | Data preparation, training and evaluation |
| `forest_cover_ann.keras` | Trained model |
| `forest_scaler.pkl` | Fitted scaler |

The notebook saves the scaler as `labels.pkl`. Rename it to `forest_scaler.pkl`, or change that line in the last code cell.

## Setup

```bash
pip install numpy pandas tensorflow scikit-learn matplotlib seaborn joblib jupyter
```

## Run the notebook

The data path points to Kaggle (`/kaggle/input/...`). To run locally, download `covtype.csv`, change the path in the `pd.read_csv` cell, and change the `/kaggle/working/` save paths.

```bash
jupyter notebook forest-cover-ann.ipynb
```

## Use the trained model

`new_data.csv` needs the same 54 feature columns, in the same order as the training data, without `Cover_Type`.

```python
import joblib
import pandas as pd
import tensorflow as tf

model = tf.keras.models.load_model("forest_cover_ann.keras")
scaler = joblib.load("forest_scaler.pkl")

new_data = pd.read_csv("new_data.csv")
probs = model.predict(scaler.transform(new_data))
cover_type = probs.argmax(axis=1) + 1
print(cover_type)
```

## Limitations

- Rare classes are recognised less reliably.
- A random split can place neighbouring land patches in both training and test sets, so accuracy on a new region may be lower.
- No other model types have been compared.
