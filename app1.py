import io
import sqlite3
import joblib
import pandas as pd
from flask import Flask, Response, redirect, render_template, request, url_for

app = Flask(__name__)

# Load Trained Model
model = joblib.load("loan_model.pkl")


# Initialize SQLite Database
def init_db():
    conn = sqlite3.connect("loan_records.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS loan_applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            applicant_name TEXT,
            age INTEGER,
            gender TEXT,
            education TEXT,
            person_income REAL,
            employee_experience INTEGER,
            home_ownership TEXT,
            loan_amount REAL,
            loan_intent TEXT,
            loan_interest_rate REAL,
            loan_percentage REAL,
            credit_history INTEGER,
            credit_score INTEGER,
            previous_loan TEXT,
            status TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


init_db()


def save_to_db(data, status, confidence):
    conn = sqlite3.connect("loan_records.db")
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO loan_applications (
            applicant_name, age, gender, education, person_income, employee_experience,
            home_ownership, loan_amount, loan_intent, loan_interest_rate,
            loan_percentage, credit_history, credit_score, previous_loan,
            status, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            data["Applicant Name"],
            data["Age"],
            data["Gender"],
            data["Education"],
            data["Person Income"],
            data["Employee Experience"],
            data["Home Onwership"],
            data["Loan Amount"],
            data["Loan Intent"],
            data["Loan interest Rate"],
            data["Loan percentage"],
            data["Credit History"],
            data["Credit Score"],
            data["Previous Loan"],
            status,
            confidence,
        ),
    )
    conn.commit()
    conn.close()


def get_all_records():
    conn = sqlite3.connect("loan_records.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM loan_applications ORDER BY created_at DESC"
    )
    records = cursor.fetchall()
    conn.close()
    return records


def predict_loan_status(input_dict):
    model_input = {k: v for k, v in input_dict.items() if k != "Applicant Name"}
    input_df = pd.DataFrame([model_input])
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    approval_probability = round(probabilities[1] * 100, 2)
    status = "Approved" if prediction == 1 else "Rejected"
    return status, approval_probability


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        data = {
            "Applicant Name": request.form.get("Applicant Name", "Anonymous"),
            "Age": int(request.form["Age"]),
            "Gender": request.form["Gender"],
            "Education": request.form["Education"],
            "Person Income": float(request.form["Person Income"]),
            "Employee Experience": int(request.form["Employee Experience"]),
            "Home Onwership": request.form["Home Onwership"],
            "Loan Amount": float(request.form["Loan Amount"]),
            "Loan Intent": request.form["Loan Intent"],
            "Loan interest Rate": float(request.form["Loan interest Rate"]),
            "Loan percentage": float(request.form["Loan percentage"]),
            "Credit History": int(request.form["Credit History"]),
            "Credit Score": int(request.form["Credit Score"]),
            "Previous Loan": request.form["Previous Loan"],
        }
        status, confidence = predict_loan_status(data)
        save_to_db(data, status, confidence)
        result = {
            "status": status,
            "confidence": confidence,
            "data": data,
        }

    history = get_all_records()
    return render_template("index.html", result=result, history=history)


# -------------------------------------------------------------
# NEW ROUTE: EXPORT SQLite RECORDS TO CSV
# -------------------------------------------------------------
@app.route("/export_csv")
def export_csv():
    conn = sqlite3.connect("loan_records.db")
    df = pd.read_sql_query(
        "SELECT * FROM loan_applications ORDER BY created_at DESC", conn
    )
    conn.close()

    # Create CSV stream in memory
    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-disposition": "attachment; filename=loan_applications_report.csv"
        },
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)