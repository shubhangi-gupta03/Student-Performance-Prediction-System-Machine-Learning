# train_model.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib

DATA_PATH = "sample_data/student_sample.csv"  # replace with your csv path
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    return df

def prepare_features(df):
    # Expecting columns example: ['age','sex','study_hours','attendance','G1','G2','G3','previous_failures','family_support','internet']
    # Create Pass/Fail target: pass if G3 >= 10 (adjust threshold)
    df = df.copy()
    df['Pass'] = (df['G3'] >= 10).astype(int)
    # Drop final grade if you only want classification features; we can keep G1,G2
    X = df.drop(columns=['G3', 'Pass'])
    y = df['Pass']
    return X, y

def build_preprocessor(X):
    # split columns
    numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])
    return preprocessor

def train_and_save_models(X, y):
    preprocessor = build_preprocessor(X)
    # Logistic Regression pipeline
    lr_pipeline = Pipeline(steps=[('pre', preprocessor),
                                  ('clf', LogisticRegression(max_iter=1000))])
    # Random Forest pipeline
    rf_pipeline = Pipeline(steps=[('pre', preprocessor),
                                  ('clf', RandomForestClassifier(n_estimators=200, random_state=42))])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    lr_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    # Evaluate
    for name, pipe in [('LogisticRegression', lr_pipeline), ('RandomForest', rf_pipeline)]:
        preds = pipe.predict(X_test)
        print(f"==== {name} ====")
        print("Accuracy:", accuracy_score(y_test, preds))
        print("F1:", f1_score(y_test, preds))
        print(classification_report(y_test, preds))

    # Save models
    joblib.dump(lr_pipeline, os.path.join(MODEL_DIR, 'logreg_model.joblib'))
    joblib.dump(rf_pipeline, os.path.join(MODEL_DIR, 'rf_model.joblib'))
    print("Models saved to", MODEL_DIR)

if __name__ == "__main__":
    df = load_data(DATA_PATH)
    X, y = prepare_features(df)
    train_and_save_models(X, y)
