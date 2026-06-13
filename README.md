# Customer Churn Prediction

An end-to-end machine-learning project on the Telco customer-churn dataset:
**clean → explore → model → interpret**. The goal is to predict which customers
are likely to cancel, and — just as important for a business — to explain *why*.

## The problem

A telecom company loses revenue every time a customer leaves. Of the 7,043
customers in this dataset, **26.5% churned**. If we can flag at-risk customers
early and understand the drivers, retention efforts can be targeted instead of
sprayed across the whole base.

## What the data says

![EDA](results/eda.png)

The single clearest driver is **contract type**:

| Contract       | Churn rate |
|----------------|-----------:|
| Month-to-month |      42.7% |
| One year       |      11.3% |
| Two year       |       2.8% |

Customers also churn most heavily in their **first few months** (the left spike
in the tenure plot), and churn concentrates among those on **higher monthly
charges**. These three signals — short tenure, month-to-month contract, high
monthly charge — describe the typical churner.

## Modelling

Two models are compared, both wrapped in a scikit-learn `Pipeline` (scaling +
one-hot encoding + estimator) so preprocessing is fit only on training data.
Both use `class_weight="balanced"` because churners are the minority class.

| Model               | Accuracy | Precision (churn) | Recall (churn) | ROC-AUC |
|---------------------|---------:|------------------:|---------------:|--------:|
| Logistic Regression |    0.752 |             0.522 |          0.807 |   0.851 |
| Random Forest       |    0.787 |             0.596 |          0.615 |   0.838 |

**Logistic regression wins on ROC-AUC (0.851)** and, more usefully here, catches
**81% of churners** (recall). For a retention campaign, recall matters more than
raw accuracy — missing a customer who leaves is costlier than contacting one who
would have stayed.

![ROC curves](results/roc_curves.png)

The most predictive features line up with the EDA: tenure, contract type, total
charges, and fiber-optic internet service.

![Feature importance](results/feature_importance.png)

## Project structure

```
churn-prediction/
├── churn/
│   ├── data.py        # load + clean (TotalCharges fix, target encoding)
│   └── pipeline.py    # preprocessing + model pipelines
├── eda.py             # exploratory plots
├── train.py           # train, evaluate, save diagnostics
├── data/
│   └── telco_churn.csv
├── requirements.txt
└── results/           # generated plots + model_comparison.csv
```

## Quickstart

```bash
pip install -r requirements.txt

python eda.py      # writes results/eda.png and prints churn breakdowns
python train.py    # trains both models, writes ROC / confusion-matrix / feature plots
```

## Data

Telco Customer Churn — a widely used public sample dataset originally published
by IBM. Included in `data/` for reproducibility.

## License

MIT — see [LICENSE](LICENSE).
