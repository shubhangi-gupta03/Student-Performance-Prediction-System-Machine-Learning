# app.py
from flask import Flask, render_template, request, redirect, url_for, send_file, flash
import pandas as pd, os, io
from utils import load_models, predict_df, get_fail_report
import joblib
import plotly
import plotly.express as px
import json

app = Flask(__name__)
app.secret_key = "replace-with-a-random-secret"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

models = load_models()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/upload', methods=['GET','POST'])
def upload_page():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            flash("Please upload a CSV file")
            return redirect(request.url)
        df = pd.read_csv(file)
        out = predict_df(models, df)
        # save output in session-like file - for simplicity store here
        out.to_csv(os.path.join(UPLOAD_FOLDER, 'latest_output.csv'), index=False)
        fails = get_fail_report(out)
        fails.to_csv(os.path.join(UPLOAD_FOLDER, 'latest_fails.csv'), index=False)
        # create simple Plotly chart json for analysis page
        fig = px.histogram(out, x='PassFail', title='Pass vs Fail Count')
        graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        return render_template('upload.html', tables=[out.head(50).to_html(classes='table table-striped', index=False)], graphJSON=graphJSON)
    return render_template('upload.html')

@app.route('/analysis')
def analysis_page():
    # load the latest output
    path = os.path.join(UPLOAD_FOLDER, 'latest_output.csv')
    if not os.path.exists(path):
        flash("No predictions available. Upload a CSV first.")
        return redirect(url_for('upload_page'))
    df = pd.read_csv(path)
    # create some Plotly figures
    fig1 = px.histogram(df, x='PassFail', title='Pass vs Fail Count')
    fig2 = px.histogram(df, x='study_hours', nbins=20, title='Study Hours Distribution')
    # Feature importance placeholder: using random forest if available
    rf = models.get('rf')
    importance_data = []
    try:
        # attempt to extract feature names from pipeline preprocessors
        # naive approach: show top 10 importances if available
        clf = rf.named_steps['clf']
        importances = clf.feature_importances_
        # we cannot easily map to original feature names if column transformer used,
        # so we'll show indices
        importance_data = sorted(enumerate(importances.tolist()), key=lambda x: x[1], reverse=True)[:10]
    except Exception:
        importance_data = []
    return render_template('analysis.html', fig1=fig1.to_html(full_html=False), fig2=fig2.to_html(full_html=False), importance_data=importance_data)

@app.route('/reports')
def reports_page():
    # show fail report and link to download
    fail_path = os.path.join(UPLOAD_FOLDER, 'latest_fails.csv')
    out_path = os.path.join(UPLOAD_FOLDER, 'latest_output.csv')
    if not os.path.exists(out_path):
        flash("No reports available. Upload a CSV first.")
        return redirect(url_for('upload_page'))
    fails = pd.read_csv(fail_path) if os.path.exists(fail_path) else pd.DataFrame()
    return render_template('reports.html', tables=[fails.to_html(classes='table table-striped', index=False)])

@app.route('/download/fails')
def download_fails():
    fail_path = os.path.join(UPLOAD_FOLDER, 'latest_fails.csv')
    if not os.path.exists(fail_path):
        flash("No fail report to download.")
        return redirect(url_for('reports_page'))
    return send_file(fail_path, as_attachment=True)
from flask import send_from_directory

@app.route('/download_sample')
def download_sample():
    return send_from_directory('sample_data', 'sample_student_template.csv', as_attachment=True)



if __name__ == "__main__":
    app.run(debug=True)
