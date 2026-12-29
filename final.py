import os
import sqlite3
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, session
from keras.models import model_from_json, Sequential
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def get_db():
    return sqlite3.connect("users.db")

with get_db() as db:
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            mobile TEXT,
            password TEXT
        )
    """)



IMAGE_SIZE = 150   
label_names = ['Hepatic_Steatosis', 'Healthy']


remedy_suggestions = {
    "Hepatic_Steatosis": """
    Hepatic_Steatosis
    """,
    "Healthy": """
    Healthy
    """
}


with open("liver_model.json") as f:
    model_json = f.read()

model = tf.keras.models.model_from_json(
    model_json,
    custom_objects={'Sequential': Sequential}
)
model.load_weights("liver_model.h5")



@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"]
        mobile = request.form["mobile"]
        password = request.form["password"]

        with get_db() as db:
            db.execute(
                "INSERT INTO users (name,mobile,password) VALUES (?,?,?)",
                (name,mobile,password)
            )
        return redirect(url_for("login"))
    return render_template("signup.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        name = request.form["name"]
        password = request.form["password"]

        with get_db() as db:
            user = db.execute(
                "SELECT * FROM users WHERE name=? AND password=?",
                (name,password)
            ).fetchone()

        if user:
            session["user"] = name
            return redirect(url_for("out"))
    return render_template("login.html")

@app.route("/out", methods=["GET","POST"])
def out():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    confidence = None
    suggestion = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        filename = file.filename
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        
        img = image.load_img(path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img = image.img_to_array(img)
        img = np.expand_dims(img, axis=0) / 255.0  

        preds = model.predict(img)
        idx = np.argmax(preds)

        result = label_names[idx]
        confidence = preds[0][idx] * 100
        suggestion = remedy_suggestions[result]

        image_path = f"uploads/{filename}"

    return render_template(
        "out.html",
        result=result,
        confidence=confidence,
        suggestion=suggestion,
        image_path=image_path
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))



if __name__ == "__main__":
    app.run()
