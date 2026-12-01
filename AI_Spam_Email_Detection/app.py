import os
import sys

# Ensure this directory is on sys.path and resolve templates/static relative to app.py
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from flask import Flask, render_template, request
from train_model import train_model

# 1. Initialize the Flask application
app = Flask(
    __name__,
    template_folder=os.path.join(base_dir, "templates"),
    static_folder=os.path.join(base_dir, "static"),
)

# 2. Train the model once when the Flask server starts
print("Training the model once at startup... Please wait.")
model, vectorizer, stats = train_model()
print(f"Model successfully trained with accuracy: {stats['accuracy']}%")

# 3. Route for the homepage
@app.route("/", methods=["GET", "POST"])
def home():
    prediction_text = None
    error_message = None
    original_message = ""

    # Check if the user submitted the form (clicked Detect Spam)
    if request.method == "POST":
        raw_message = request.form.get("message", "")
        clean_message = raw_message.strip()

        # TEST CASE 1: Empty Input ("")
        if len(raw_message) == 0:
            error_message = "Please enter a message."
            original_message = ""
        # TEST CASE 2: Only Spaces ("       ")
        elif len(clean_message) == 0:
            error_message = "Please enter a valid message."
            original_message = raw_message
        else:
            original_message = raw_message
            try:
                # Safely convert message using the trained CountVectorizer
                message_vector = vectorizer.transform([clean_message])

                # Predict using the trained Multinomial Naive Bayes model
                prediction = model.predict(message_vector)[0]

                # Map prediction: 1 -> SPAM, 0 -> NOT SPAM
                if prediction == 1:
                    prediction_text = "SPAM"
                else:
                    prediction_text = "NOT SPAM"
            except Exception as e:
                # Handle unexpected processing errors safely
                error_message = "An error occurred while processing your message."

    # Send prediction, error, user message, and real metrics to index.html
    return render_template(
        "index.html",
        prediction=prediction_text,
        error=error_message,
        original_message=original_message,
        stats=stats
    )

if __name__ == "__main__":
    app.run(debug=True)
