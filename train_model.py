
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("Loading Amazon customer reviews...")

# Load dataset
df = pd.read_csv("cleaned_amazon_reviews.csv")

# Select required columns
df = df[["cleaned_review", "sentiment_category"]].copy()

# Clean data
df = df.dropna()
df["cleaned_review"] = df["cleaned_review"].astype(str).str.strip()
df["sentiment_category"] = (
    df["sentiment_category"].astype(str).str.lower().str.strip()
)

df = df[df["cleaned_review"] != ""]
df = df[df["sentiment_category"].isin(
    ["positive", "negative", "neutral"]
)]

# Remove exact duplicate reviews
df = df.drop_duplicates(subset=["cleaned_review"])

print("\nDataset shape:", df.shape)
print("\nSentiment distribution:")
print(df["sentiment_category"].value_counts())

# Input and output
X = df["cleaned_review"]
y = df["sentiment_category"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train
print("\nTraining model...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=["negative", "neutral", "positive"],
    zero_division=0
))

# Confusion matrix
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Neutral", "Positive"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Amazon Reviews - Sentiment Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# Save trained model
with open("sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save dataset for dashboard
output_df = pd.DataFrame({
    "review": X,
    "sentiment": y
})

output_df.to_csv("reviews.csv", index=False)

print("\nTraining completed successfully!")
print("Model saved: sentiment_model.pkl")
print("Dashboard data saved: reviews.csv")
print("Confusion matrix saved: confusion_matrix.png")
