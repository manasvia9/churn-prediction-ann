# ANN-Based Customer Churn Prediction

An artificial neural network (ANN) that predicts whether a telecom customer is likely to leave (churn), served through a FastAPI backend with a simple web form. For each customer it returns the churn probability, a risk level (Low / Medium / High) and a suggested retention action.

Built with TensorFlow/Keras, Scikit-learn and FastAPI.

![App demo](images/app_demo.png)

## Problem

Winning a new customer costs more than keeping an existing one. If a telecom company can tell which customers are likely to leave, it can offer them a better plan or contract before they go. This project builds that prediction system end to end: data analysis, model training, evaluation and deployment.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle): 7,043 customers, 21 columns (tenure, contract type, monthly charges, internet service, add-on services and more). About 26.5% of customers churned, so the classes are imbalanced.


## Approach

1. **EDA:** explored churn against contract type, tenure and monthly charges (Pandas, Matplotlib, Seaborn).
2. **Cleaning:**
   - `TotalCharges` was stored as text because 11 rows (all customers with tenure 0) held a blank value. I converted it to numeric and filled the blanks with 0, since those customers had not been billed yet.
   - Dropped `customerID`.
   - Merged "No internet service" and "No phone service" into "No" for the seven add-on columns, because they repeat information held in other columns.
3. **Preprocessing:**
   - Yes/No columns became 1/0, and `InternetService`, `Contract` and `PaymentMethod` were one-hot encoded (`drop_first=True`), giving 23 features.
   - Stratified 80/20 train/test split (5,634 / 1,409 rows).
   - `StandardScaler` on `tenure`, `MonthlyCharges` and `TotalCharges`, **fitted on the training set only** to avoid data leakage.
4. **Model:** a dense ANN in Keras.

   | Layer | Details |
   |---|---|
   | Input | 23 features |
   | Dense | 32 units, ReLU |
   | Dropout | 0.3 |
   | Dense | 16 units, ReLU |
   | Dropout | 0.2 |
   | Output | 1 unit, sigmoid (churn probability) |

   1,313 trainable parameters. Binary cross-entropy loss, Adam optimizer, class weights to handle the imbalance, and early stopping on validation loss (training stopped after about 15 epochs).

## Results

Evaluated on the 1,409 held-out customers, with a 0.5 decision threshold:

| Metric | Score |
|---|---|
| Accuracy | 0.74 |
| Precision | 0.507 |
| Recall | 0.802 |
| F1-score | 0.621 |
| ROC-AUC | 0.839 |

![Confusion matrix](images/confusion_matrix.png)

Of the 374 customers who actually churned, the model caught 300 (recall 0.80) and missed 74. It also raised 292 false alarms, so only about half of the customers it flags really churn.

**Why accuracy is not the main metric:** about 73.5% of customers stay, so a model that always predicts "no churn" would already score about 73.5% accuracy while catching no churners at all. For retention, missing a churner costs more than offering an unnecessary discount, so recall and ROC-AUC matter more here. Class weights were used on purpose to favour recall.

## What drives churn?

Permutation importance (shuffle one feature on the test set and measure the drop in ROC-AUC):

![Feature importance](images/feature_importance.png)

`tenure` was by far the most influential feature, followed by monthly charges and contract type (shown as two bars because of one-hot encoding). Online security, total charges, fiber optic internet, tech support and electronic check payment also ranked in the top 10. Together with the EDA, this points to new, month-to-month, higher-paying customers as the highest-risk group. Permutation importance shows what the model relies on, not a proven cause of churn.

## The application

`POST /predict` accepts the customer's details as JSON and returns:

```json
{
  "churn_probability": 0.889,
  "prediction": "Churn",
  "risk_level": "High",
  "retention_action": "Offer a discounted 1-year contract; Offer free tech support for 3 months; ..."
}
```

- **Validation:** Pydantic rejects invalid input (for example an unknown contract type or a negative tenure) with a 422 error before it reaches the model.
- **Preprocessing at prediction time:** the same scaler and the same training column order are loaded from `models/`, so new input is processed exactly as the training data was.
- **Risk levels:** probability below 0.3 is Low, 0.3 to 0.6 is Medium, 0.6 and above is High.
- **Retention actions:** simple rules based on the churn drivers (month-to-month contract, no tech support or online security, high monthly charges). The ANN decides who is at risk, and the rules decide what to offer.
- **Web form:** `GET /` serves an HTML page that sends the form to `/predict` and shows the result.
- **Docs:** interactive API documentation at `/docs`.

## Project structure

```
churn-prediction-ann/
├── app/
│   ├── main.py          # FastAPI app and endpoints
│   ├── schemas.py       # Pydantic input/output models
│   ├── predict.py       # preprocessing, model, risk level, retention rules
│   └── static/index.html
├── models/              # trained model, scaler, column order
├── notebooks/           # EDA, training and evaluation
├── images/
├── requirements.txt
└── test_predict.py
```

## Run it locally

Tested with Python 3.13 and TensorFlow 2.22.

```bash
git clone https://github.com/manasvia9/churn-prediction-ann.git
cd churn-prediction-ann
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Once the server is running, open `http://127.0.0.1:8000/` in your browser for the form, or `http://127.0.0.1:8000/docs` for the API docs. These addresses work only on your own computer while the server is running.
*Screenshot of the app running locally (see "Run it locally" below).*

`scikit-learn` is pinned to 1.6.1 because `scaler.pkl` was saved with that version.

## Limitations and future work

- Precision is about 0.51, so many flagged customers will not actually leave. The threshold was kept at 0.5 and could be tuned using the real cost of a false alarm versus a lost customer.
- The results come from a single train/test split on a public sample dataset.
- Retention suggestions are hand-written rules, not learned from data.
- Next steps: compare against gradient boosting (XGBoost), add SHAP explanations, and containerize the API with Docker.

## Author

Aeitha Manasvi