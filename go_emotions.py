from openai import OpenAI
from datasets import load_dataset
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("MY_API_KEY")

client = OpenAI(api_key=key)
# =========================
# CONFIG
# =========================
EMBEDDING_MODEL = "text-embedding-3-small"
NUM_LABELS = 28
LIMIT = 100  # test safe


# =========================
# INIT
# =========================
client = OpenAI(api_key=key)


# =========================
# LOAD DATA
# =========================
dataset = load_dataset("go_emotions", split="train")
texts = dataset["text"][:LIMIT]
labels = dataset["labels"][:LIMIT]

# =========================
# ENCODE TEXTS
# =========================
X = []

for text in texts:
    emb = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    ).data[0].embedding
    X.append(emb)

X = np.array(X)


# =========================
# ENCODE LABELS
# =========================
y = np.zeros((len(labels), NUM_LABELS))

for i, labs in enumerate(labels):
    for lab in labs:
        y[i, lab] = 1


# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# TRAIN MODEL
# =========================
model = OneVsRestClassifier(LinearSVC())
model.fit(X_train, y_train)


# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

print("F1 micro :", f1_score(y_test, y_pred, average="micro"))
print("F1 macro :", f1_score(y_test, y_pred, average="macro"))


# =========================
# SIMPLE APPLICATION TEST
# =========================
user_text = "I feel sad and lonely today"

user_embedding = client.embeddings.create(
    model=EMBEDDING_MODEL,
    input=user_text
).data[0].embedding

user_embedding = np.array(user_embedding).reshape(1, -1)

user_pred = model.predict(user_embedding)[0]

predicted_emotions = np.where(user_pred == 1)[0]

print("User text :", user_text)
print("Predicted emotion IDs :", predicted_emotions)

joblib.dump(model, "emotion_svm.pkl")
print("Model saved.")
