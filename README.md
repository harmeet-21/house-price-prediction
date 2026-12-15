# House Price Prediction System

Predicts residential asking prices in Indian cities using machine learning.

## Setup
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run
1. Run all cells in `notebooks/house_price_prediction.ipynb`.
2. Start the app: `streamlit run app/app.py`

## Results
| Model | Cross-validation R² |
|---|---|
| Ridge | 0.650 |
| Random Forest | 0.732 |
| Gradient Boosting | 0.740 |

## Limitations
Uses asking prices, not sale prices, and has no data on property age or amenities.