# predict.py
from utils import load_models, predict_df, get_fail_report
import pandas as pd

def predict_from_csv(path):
    df = pd.read_csv(path)
    models = load_models()
    out = predict_df(models, df)
    fails = get_fail_report(out)
    return out, fails

if __name__ == "__main__":
    out, fails = predict_from_csv("sample_data/student_sample.csv")
    print(out.head())
    print("Failed students:", len(fails))
