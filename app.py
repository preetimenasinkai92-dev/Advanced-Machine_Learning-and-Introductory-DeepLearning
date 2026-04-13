import pandas as pd
import sqlite3
from flask import Flask, render_template, request, redirect, session
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)
app.secret_key = "secret123"

# ---------------- DATABASE ---------------- #
conn = sqlite3.connect("users.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    password TEXT
)
""")
conn.commit()

# ---------------- ML MODEL ---------------- #
df = pd.read_csv(r"C:\Users\Preeti\OneDrive\Desktop\kkk\fule_price.csv")

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("(", "").str.replace(")", "")

if "date" in df.columns:
    df = df.drop(columns=["date"])

le_country = LabelEncoder()
le_region = LabelEncoder()
le_income = LabelEncoder()
le_subsidy = LabelEncoder()

df["country"] = le_country.fit_transform(df["country"])
df["region"] = le_region.fit_transform(df["region"])
df["income_level"] = le_income.fit_transform(df["income_level"])
df["subsidy_level"] = le_subsidy.fit_transform(df["subsidy_level"])

X = df.drop(columns=["petrol_usd_liter"])
y = df["petrol_usd_liter"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

accuracy = r2_score(y_test, model.predict(X_test))

# ---------------- ROUTES ---------------- #

@app.route("/")
def home():
    if "user" in session:
        return render_template("index.html")
    return redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = request.form["username"]
        pwd = request.form["password"]

        cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (user, pwd))
        result = cursor.fetchone()

        if result:
            session["user"] = user
            return redirect("/")
        else:
            return render_template("login.html", error="Invalid Credentials")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        user = request.form["username"]
        pwd = request.form["password"]

        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (user, pwd))
        conn.commit()

        return redirect("/login")

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        country = le_country.transform([request.form["country"]])[0]
        region = le_region.transform([request.form["region"]])[0]
        income = le_income.transform([request.form["income"]])[0]
        subsidy = le_subsidy.transform([request.form["subsidy"]])[0]

        diesel = float(request.form["diesel"])
        lpg = float(request.form["lpg"])
        brent = float(request.form["brent"])
        tax = float(request.form["tax"])

        input_data = [[
            country, region, income, subsidy,
            diesel, lpg, brent, tax
        ]]

        prediction = model.predict(input_data)

        return render_template("index.html",
                               prediction=f"{prediction[0]:.3f}",
                               accuracy=f"{accuracy:.2f}")

    except Exception as e:
        return render_template("index.html", prediction=str(e))


if __name__ == "__main__":
    app.run(debug=True)