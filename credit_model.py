"""Core credit-risk logic: features, demo data, CatBoost training, scoring,
SHAP reason codes and lending-decision rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "credit_model.cbm"
METRICS_PATH = BASE / "credit_model_metrics.json"

CAT_FEATURES = ["employment_type", "home_ownership", "loan_purpose"]
FEATURES = [
    "annual_income", "employment_type", "employment_years", "home_ownership",
    "loan_amount", "loan_term_months", "loan_purpose", "credit_history_years",
    "open_accounts", "credit_utilization", "delinquencies_2y", "prior_default",
    "debt_to_income", "loan_to_income",
]
FEATURE_LABELS = {
    "annual_income": "Annual income", "employment_type": "Employment type",
    "employment_years": "Years in current job", "home_ownership": "Home ownership",
    "loan_amount": "Loan amount", "loan_term_months": "Loan term",
    "loan_purpose": "Loan purpose", "credit_history_years": "Credit history length",
    "open_accounts": "Open accounts", "credit_utilization": "Credit utilization",
    "delinquencies_2y": "Recent delinquencies", "prior_default": "Prior default",
    "debt_to_income": "Debt-to-income", "loan_to_income": "Loan-to-income",
}

# Score scaling: 650 points at 20:1 good/bad odds, +40 points doubles the odds
_FACTOR = 40 / np.log(2)
_OFFSET = 650 - _FACTOR * np.log(20)


# --------------------------------------------------------------------------
# Features and demo data
# --------------------------------------------------------------------------
def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive ratio features from raw application fields."""
    df = raw.copy()
    df["debt_to_income"] = df["monthly_debt_payments"] / (df["annual_income"] / 12)
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
    return df[FEATURES]


def generate_synthetic_data(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Synthetic loan history for demonstration. Replace with real data."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(11.0, 0.5, n).round(-2)
    raw = pd.DataFrame({
        "annual_income": income,
        "employment_type": rng.choice(["salaried", "self_employed", "contract"], n, p=[.65, .20, .15]),
        "employment_years": rng.gamma(2.0, 3.0, n).clip(0, 40).round(1),
        "home_ownership": rng.choice(["rent", "mortgage", "own"], n, p=[.40, .40, .20]),
        "loan_amount": rng.uniform(2000, 50000, n).round(-2),
        "loan_term_months": rng.choice([24, 36, 48, 60], n),
        "loan_purpose": rng.choice(["debt_consolidation", "home_improvement", "auto", "education", "other"], n),
        "credit_history_years": rng.gamma(3.0, 3.0, n).clip(0, 40).round(1),
        "open_accounts": rng.integers(1, 15, n),
        "credit_utilization": rng.beta(2, 3, n).round(2),
        "delinquencies_2y": rng.poisson(0.35, n),
        "prior_default": (rng.random(n) < 0.05).astype(int),
        "monthly_debt_payments": (income / 12 * rng.uniform(0.0, 0.5, n)).round(0),
    })
    X = build_features(raw)
    logit = (-4.3 + 3.5 * X.debt_to_income + 1.6 * X.credit_utilization
             + 0.55 * X.delinquencies_2y + 1.2 * X.prior_default
             - 0.06 * X.credit_history_years - 0.04 * X.employment_years
             + 1.0 * X.loan_to_income + 0.4 * (X.employment_type == "contract")
             + 0.3 * (X.home_ownership == "rent")
             + 0.8 * ((X.credit_utilization > 0.7) & (X.credit_history_years < 3))
             + rng.normal(0, 0.3, n))
    raw["default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return raw


# --------------------------------------------------------------------------
# Training / loading
# --------------------------------------------------------------------------
def train_and_save() -> CatBoostClassifier:
    data = generate_synthetic_data()
    X, y = build_features(data), data["default"]
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = CatBoostClassifier(iterations=600, learning_rate=0.05, depth=5,
                               eval_metric="AUC", random_seed=42, verbose=0)
    model.fit(Pool(X_tr, y_tr, cat_features=CAT_FEATURES),
              eval_set=Pool(X_val, y_val, cat_features=CAT_FEATURES),
              early_stopping_rounds=50)

    p = model.predict_proba(Pool(X_val, cat_features=CAT_FEATURES))[:, 1]
    auc = roc_auc_score(y_val, p)
    metrics = {
        "auc": round(float(auc), 3), "gini": round(float(2 * auc - 1), 3),
        "ks": round(float(ks_2samp(p[y_val == 1], p[y_val == 0]).statistic), 3),
        "default_rate": round(float(y.mean()), 3), "n_records": int(len(data)),
        "data_source": "synthetic demo data",
    }
    model.save_model(str(MODEL_PATH))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return model


def load_or_train() -> CatBoostClassifier:
    if not MODEL_PATH.exists():
        return train_and_save()
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    return model


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def pd_to_score(prob: float) -> int:
    p = min(max(prob, 1e-4), 1 - 1e-4)
    return int(round(np.clip(_OFFSET + _FACTOR * np.log((1 - p) / p), 300, 850)))


class CreditScorer:
    def __init__(self) -> None:
        self.model = load_or_train()
        self.explainer = shap.TreeExplainer(self.model)
        self.metrics = load_metrics()

    def score(self, applicant: dict) -> dict:
        X = build_features(pd.DataFrame([applicant]))
        pool = Pool(X, cat_features=CAT_FEATURES)
        prob = float(self.model.predict_proba(pool)[0, 1])
        contrib = pd.Series(self.explainer.shap_values(pool)[0], index=FEATURES)
        return {"prob": prob, "score": pd_to_score(prob),
                "contrib": contrib.sort_values(ascending=False),
                "features": X.iloc[0].to_dict()}


# --------------------------------------------------------------------------
# Lending decision rules
# --------------------------------------------------------------------------
def indicative_rate(prob: float) -> float:
    """Illustrative risk-based pricing: 6% base plus a risk spread (annual %)."""
    return round(6.0 + min(prob * 60, 18.0), 2)


def monthly_payment(amount: float, annual_rate_pct: float, months: int) -> float:
    r = annual_rate_pct / 100 / 12
    return amount / months if r == 0 else amount * r / (1 - (1 + r) ** -months)


def describe(feature: str, v) -> str:
    text = {
        "debt_to_income": lambda v: f"Existing debt payments are {v:.0%} of monthly income",
        "loan_to_income": lambda v: f"Requested loan equals {v:.0%} of annual income",
        "credit_utilization": lambda v: f"Credit utilization is {v:.0%}",
        "delinquencies_2y": lambda v: f"{int(v)} delinquency event(s) in the last 2 years",
        "prior_default": lambda v: "Prior default on record" if v else "No prior default on record",
        "credit_history_years": lambda v: f"Credit history of {v:.1f} years",
        "employment_years": lambda v: f"{v:.1f} years in current employment",
        "annual_income": lambda v: f"Annual income of ${v:,.0f}",
        "employment_type": lambda v: f"Employment type: {str(v).replace('_', ' ')}",
        "home_ownership": lambda v: f"Housing status: {v}",
        "loan_amount": lambda v: f"Loan amount of ${v:,.0f}",
        "loan_term_months": lambda v: f"Loan term of {int(v)} months",
        "loan_purpose": lambda v: f"Loan purpose: {str(v).replace('_', ' ')}",
        "open_accounts": lambda v: f"{int(v)} open credit accounts",
    }
    return text[feature](v)


def assess(scorer: CreditScorer, applicant: dict,
           approve_cut: float = 0.05, decline_cut: float = 0.15) -> dict:
    """Score an applicant and produce a full decision-support package."""
    res = scorer.score(applicant)
    prob, contrib, feats = res["prob"], res["contrib"], res["features"]

    rate = indicative_rate(prob)
    payment = monthly_payment(applicant["loan_amount"], rate, applicant["loan_term_months"])
    monthly_income = applicant["annual_income"] / 12
    post_dti = (applicant["monthly_debt_payments"] + payment) / monthly_income

    # Policy referral triggers: send otherwise-approvable files to a human
    flags = []
    if post_dti > 0.50:
        flags.append(f"Post-loan debt-to-income is {post_dti:.0%} (policy limit 50%)")
    if applicant["prior_default"]:
        flags.append("Applicant has a prior default on record")
    if applicant["delinquencies_2y"] >= 3:
        flags.append("3 or more delinquencies in the last 2 years")

    if prob >= decline_cut:
        decision = "DECLINE"
    elif prob >= approve_cut or flags:
        decision = "MANUAL REVIEW"
    else:
        decision = "APPROVE"

    risk_factors = [describe(f, feats[f]) for f, v in contrib.items() if v > 0.02][:4]
    protective = [describe(f, feats[f]) for f, v in contrib.sort_values().items() if v < -0.02][:3]

    return {
        "applicant": applicant, "prob": prob, "score": res["score"],
        "decision": decision, "flags": flags, "contrib": contrib,
        "risk_factors": risk_factors, "protective": protective,
        "terms": None if decision == "DECLINE" else {
            "rate": rate, "payment": payment,
            "payment_to_income": payment / monthly_income, "post_dti": post_dti},
        "policy": {"approve_cut": approve_cut, "decline_cut": decline_cut},
        "model_metrics": scorer.metrics,
    }


if __name__ == "__main__":
    train_and_save()
    print("Model trained:", load_metrics())
