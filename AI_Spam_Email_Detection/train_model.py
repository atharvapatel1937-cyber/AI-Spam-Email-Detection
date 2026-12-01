import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

def train_model():
    """
    Trains the Spam Detection model and returns the model, vectorizer,
    and a statistics dictionary containing real metrics from the dataset and testing set.
    """
    # 1. Load the dataset using Pandas (resolve path relative to this file for serverless compatibility)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "dataset", "spam.csv")
    df = pd.read_csv(file_path, encoding="latin-1")

    # 2. Identify the message and label columns correctly
    df = df[["v1", "v2"]]

    # 3. Convert ham into 0 and spam into 1
    df["v1"] = df["v1"].map({"ham": 0, "spam": 1})

    # Calculate real dataset statistics
    total_messages = len(df)
    total_ham = int((df["v1"] == 0).sum())
    total_spam = int((df["v1"] == 1).sum())

    # 4. Separate input messages (X) and output labels (y)
    X = df["v2"]
    y = df["v1"]

    # 5. Split data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 6. Convert text into numerical features using CountVectorizer
    vectorizer = CountVectorizer()
    X_train_cv = vectorizer.fit_transform(X_train)
    X_test_cv = vectorizer.transform(X_test)

    # 7. Train a MultinomialNB model
    model = MultinomialNB()
    model.fit(X_train_cv, y_train)

    # 8. Predict results on the testing dataset
    y_pred = model.predict(X_test_cv)

    # 9. Calculate actual model accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # 10. Actual Confusion matrix calculation
    cm = confusion_matrix(y_test, y_pred)

    # Package all real metrics for web display and evaluation
    stats = {
        "accuracy": round(accuracy * 100, 2),
        "total_messages": total_messages,
        "total_ham": total_ham,
        "total_spam": total_spam,
        "cm": {
            "tn": int(cm[0][0]),  # True Negatives (Ham correctly identified)
            "fp": int(cm[0][1]),  # False Positives (Ham wrongly marked as Spam)
            "fn": int(cm[1][0]),  # False Negatives (Spam missed as Ham)
            "tp": int(cm[1][1])   # True Positives (Spam correctly caught)
        }
    }

    return model, vectorizer, stats

if __name__ == "__main__":
    model, vectorizer, stats = train_model()
    print("=== Dataset Statistics ===")
    print(f"Total Messages: {stats['total_messages']}")
    print(f"Ham (Normal): {stats['total_ham']}")
    print(f"Spam: {stats['total_spam']}")
    print("\n=== Model Performance ===")
    print(f"Accuracy: {stats['accuracy']}%")
    print("\n=== Confusion Matrix ===")
    print(f"True Negatives: {stats['cm']['tn']} | False Positives: {stats['cm']['fp']}")
    print(f"False Negatives: {stats['cm']['fn']} | True Positives: {stats['cm']['tp']}")
