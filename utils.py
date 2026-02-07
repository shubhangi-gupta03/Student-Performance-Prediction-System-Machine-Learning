# utils.py
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.inspection import permutation_importance

MODEL_DIR = "models"

def load_models():
    lr = joblib.load(os.path.join(MODEL_DIR, 'logreg_model.joblib'))
    rf = joblib.load(os.path.join(MODEL_DIR, 'rf_model.joblib'))
    return {'logreg': lr, 'rf': rf}

def preprocess_input(df):
    # basic cleaning - fillna; add engineered features if needed
    df = df.copy()
    df.fillna(0, inplace=True)
    # If G3 exists, drop to prevent leakage
    if 'G3' in df.columns:
        df = df.drop(columns=['G3'])
    return df

def predict_df(models, df):
    X = preprocess_input(df)
    results = {}
    for name, model in models.items():
        proba = model.predict_proba(X)[:,1]  # probability of pass
        pred = model.predict(X)
        results[name] = {'prob': proba, 'pred': pred}
    # choose best model (example: random forest preference)
    chosen = 'rf' if 'rf' in models else list(models.keys())[0]
    df_out = df.copy()
    df_out['pred_'+chosen] = results[chosen]['pred']
    df_out['prob_'+chosen] = results[chosen]['prob']
    df_out['PassFail'] = df_out['pred_'+chosen].map({1:'Pass', 0:'Fail'})
    return df_out

def get_fail_report(df_out):
    # return rows which failed and simple reasons: look at feature importances
    fails = df_out[df_out['PassFail']=='Fail'].copy()
    # add placeholders for reasons - in production use SHAP/decision rules; here we give simple heuristics
    reasons = []
    for _, r in fails.iterrows():
        reason_parts = []
        if 'study_hours' in r and r['study_hours'] < 5:
            reason_parts.append("Low study hours")
        if 'attendance' in r and r['attendance'] < 70:
            reason_parts.append("Low attendance")
        if 'G1' in r and r['G1'] < 8:
            reason_parts.append("Low previous grade G1")
        if 'G2' in r and r['G2'] < 8:
            reason_parts.append("Low previous grade G2")
        if not reason_parts:
            reason_parts.append("Multiple weak indicators")
        reasons.append("; ".join(reason_parts))
    fails['Fail_Reason'] = reasons
    return fails

def feature_importance_text(model, feature_names):
    # for tree-based model
    try:
        clf = model.named_steps['clf']
        importances = clf.feature_importances_
        # If preprocessing used, mapping raw features to final columns is complex; keep generic.
        fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        return fi[:10]
    except Exception as e:
        return []
