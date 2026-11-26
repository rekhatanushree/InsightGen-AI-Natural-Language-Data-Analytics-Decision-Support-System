import os, uuid
from flask import Flask, render_template, request, jsonify, session
from werkzeug.utils import secure_filename
import pandas as pd
from dotenv import load_dotenv
from analytics_engine import analyze_question, dataset_profile

load_dotenv()
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-development-secret")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED = {".csv", ".xlsx", ".xls"}

def get_dataset():
    path = session.get("dataset_path")
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)

@app.route("/")
def home():
    return render_template("index.html")

@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose a CSV or Excel file."), 400
    ext = os.path.splitext(secure_filename(f.filename))[1].lower()
    if ext not in ALLOWED:
        return jsonify(error="Only CSV, XLSX and XLS files are supported."), 400
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_DIR, name)
    f.save(path)
    try:
        df = pd.read_csv(path) if ext == ".csv" else pd.read_excel(path)
        if df.empty:
            raise ValueError("The uploaded dataset is empty.")
    except Exception as e:
        os.remove(path)
        return jsonify(error=f"Could not read the file: {e}"), 400
    old = session.get("dataset_path")
    if old and os.path.exists(old):
        try: os.remove(old)
        except OSError: pass
    session["dataset_path"] = path
    return jsonify(profile=dataset_profile(df), preview=df.head(8).fillna("").astype(str).to_dict(orient="records"),
                   columns=list(df.columns))

@app.post("/api/ask")
def ask():
    df = get_dataset()
    if df is None:
        return jsonify(error="Upload a dataset first."), 400
    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify(error="Enter a question."), 400
    try:
        result = analyze_question(df, question)
        return jsonify(result)
    except Exception as e:
        app.logger.exception("Analysis failed")
        return jsonify(error=f"Could not analyse that question: {e}"), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
