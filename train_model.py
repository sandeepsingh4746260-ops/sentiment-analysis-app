import os
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Sample dataset
texts = [
    "I love this movie",
    "This is amazing",
    "Very good product",
    "I am happy with the service",
    "Excellent experience",
    
    "I hate this",
    "Worst product ever",
    "Very bad experience",
    "I am disappointed",
    "This is terrible"
]

labels = [
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative"
]

# Convert text into numbers
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(texts)

# Train model
model = LogisticRegression()

model.fit(X, labels)

# Create folder
os.makedirs("artifacts", exist_ok=True)

# Save model
joblib.dump(model, "artifacts/model.pkl")
joblib.dump(vectorizer, "artifacts/vectorizer.pkl")

print("Model trained successfully")