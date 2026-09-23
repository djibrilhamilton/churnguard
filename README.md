\# 🛡️ ChurnGuard — Customer Churn Prediction



> Predict which customers are about to churn, explain why, and quantify the financial impact.



\## Live Dashboard Preview



| Overview | At-Risk Clients | Business Impact | Customer Deep Dive |

|---|---|---|---|

| KPIs, churn rate, feature importance | Risk-ranked customer table | Revenue at risk, retention ROI | SHAP explanation per customer |



\## Business Value



| Signal | Estimate |

|---|---|

| Customers at risk (threshold 50%) | \~1,800 |

| Annual revenue at risk | \~$1.3M |

| Revenue saved at 15% retention | \~$195K |



\## Tech Stack



| Layer | Technology |

|---|---|

| Data manipulation | Pandas · NumPy |

| Machine learning | Scikit-learn · XGBoost |

| Explainability | SHAP |

| Dashboard | Streamlit · Plotly |

| Version control | Git · GitHub |



\## Dataset



IBM Telco Customer Churn — 7,032 customers, 21 features, 26.5% churn rate.  

Loaded directly from GitHub (no manual download needed).



\## Quickstart



```bash

git clone https://github.com/YOUR\_USERNAME/churnguard.git

cd churnguard

python -m venv venv \&\& source venv/bin/activate

pip install -r requirements.txt

python train.py

streamlit run dashboard/app.py

```



\## Model Performance



| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |

|---|---|---|---|---|---|

| Logistic Regression | 0.800 | 0.630 | 0.591 | 0.610 | 0.843 |

| Random Forest | 0.809 | 0.643 | 0.579 | 0.610 | 0.847 |

| \*\*XGBoost\*\* | \*\*0.813\*\* | \*\*0.648\*\* | \*\*0.728\*\* | \*\*0.624\*\* | \*\*0.856\*\* |



XGBoost selected as production model for best ROC-AUC and Recall (minimising false negatives is critical in churn detection).



\## Project Structure



```

churnguard/

├── src/

│   ├── data\_loader.py      # Dataset loading

│   ├── preprocessing.py    # Feature engineering pipeline

│   ├── model.py            # Training + SHAP

│   └── business.py         # Business metrics \& scenarios

├── dashboard/

│   └── app.py              # Streamlit dashboard (4 pages)

├── models/                 # Auto-created after train.py

├── train.py                # Training entry point

└── requirements.txt

```

