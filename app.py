from openai import OpenAI
from datasets import load_dataset
import sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("MY_API_KEY")

client = OpenAI(api_key=key)

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Je suis triste"
)

embedding_vector = response.data[0].embedding
print(len(embedding_vector))  # Tu vas voir → 1536 dimensions
print(embedding_vector[:10])  # Juste un aperçu

def load_goemotions(split="train"):
    dataset = load_dataset("go_emotions", split=split)

    texts = dataset["text"]
    labels = dataset["labels"]

    return texts, labels


def encode_texts(texts, model="text-embedding-3-small"):
    X = []
    for text in texts:
        emb = client.embeddings.create(
            model=model,
            input=text
        ).data[0].embedding
        X.append(emb)

    return np.array(X)


NUM_LABELS = 28
def encode_labels(labels):
    y = np.zeros((len(labels), NUM_LABELS))
    for i, labs in enumerate(labels):
        for lab in labs:
            y[i, lab] = 1
    return y


def prepare_dataset(texts, labels):
    X = encode_texts(texts)
    y = encode_labels(labels)
    return X, y

def split_data(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=42)


def train_svm(X_train, y_train):
    model = OneVsRestClassifier(LinearSVC())
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average="micro")
    print("F1-score:", f1)

