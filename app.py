from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import os
import joblib
import numpy as np
import cv2

# =====================================================
# APP CONFIG
# =====================================================
app = Flask(__name__)
app.secret_key = "stroke_prediction_secret_key"

# =====================================================
# PATHS
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_NAME = os.path.join(BASE_DIR, "users.db")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# LOAD MODELS
# =====================================================
clinical_model = joblib.load(os.path.join(MODEL_DIR, "clinical_svm.pkl"))
mri_model = joblib.load(os.path.join(MODEL_DIR, "mri_svm.pkl"))

# =====================================================
# DATABASE
# =====================================================
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# =====================================================
# LOGIN
# =====================================================
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect(DB_NAME)
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM users WHERE email=? AND password=?",
            (email, password)
        )
        user = cur.fetchone()
        conn.close()

        if user:
            session["user"] = user[1]
            return redirect(url_for("dashboard"))

        flash("Invalid login credentials", "error")
        return redirect(url_for("login"))

    return render_template("login.html")

# =====================================================
# REGISTER
# =====================================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        try:
            conn = sqlite3.connect(DB_NAME)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, password)
            )
            conn.commit()
            conn.close()

            # ✅ SUCCESS POPUP
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))

        except:
            flash("User already exists!", "error")
            return redirect(url_for("register"))

    return render_template("register.html")

# =====================================================
# DASHBOARD
# =====================================================
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", user=session["user"])

# =====================================================
# LOGOUT
# =====================================================
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# =====================================================
# CLINICAL PREDICTION
# =====================================================
@app.route("/clinical", methods=["GET", "POST"])
def clinical():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        gender = int(request.form["gender"])
        age = float(request.form["age"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        ever_married = int(request.form["ever_married"])
        work_type = int(request.form["work_type"])
        residence = int(request.form["residence"])
        glucose = float(request.form["glucose"])
        bmi = float(request.form["bmi"])
        smoking = int(request.form["smoking"])

        input_data = np.array([[gender, age, hypertension, heart_disease,
                                ever_married, work_type, residence,
                                glucose, bmi, smoking]])

        base_prob = clinical_model.predict_proba(input_data)[0][1]
        risk_score = base_prob

        if hypertension == 1:
            risk_score += 0.15
        if glucose >= 200:
            risk_score += 0.15
        elif glucose >= 140:
            risk_score += 0.08
        if bmi >= 30:
            risk_score += 0.10
        elif bmi >= 25:
            risk_score += 0.05
        if smoking == 2:
            risk_score += 0.07
        elif smoking == 1:
            risk_score += 0.04

        risk_score = min(risk_score, 1.0)

        if risk_score >= 0.40:
            result = "High Stroke Risk"
        elif risk_score >= 0.20:
            result = "Moderate Stroke Risk"
        else:
            result = "No Stroke Risk"

        return render_template(
            "result.html",
            result=result,
            probability=round(risk_score * 100, 2)
        )

    return render_template("clinical_form.html")

# =====================================================
# MRI IMAGE PREDICTION
# =====================================================
@app.route("/image", methods=["GET", "POST"])
def image():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        image_file = request.files["image"]

        if image_file.filename != "":
            img_path = os.path.join(UPLOAD_FOLDER, image_file.filename)
            image_file.save(img_path)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (128, 128))

            hog = cv2.HOGDescriptor()
            features = hog.compute(img).reshape(1, -1)

            stroke_prob = mri_model.predict_proba(features)[0][1]

            if stroke_prob >= 0.85:
                result = "Stroke Detected"
            elif stroke_prob <= 0.40:
                result = "No Stroke Detected"
            else:
                result = "Further Diagnosis Required"

            return render_template(
                "result.html",
                result=result,
                probability=round(stroke_prob * 100, 2)
            )

    return render_template("image_upload.html")

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
