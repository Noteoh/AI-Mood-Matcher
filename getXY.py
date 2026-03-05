from openai import OpenAI
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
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
BATCH_SIZE = 100  # safe
MAX_SAMPLES = None  # None = toute la dataset (~58k)

# =========================
# INIT
# =========================
client = OpenAI(api_key=key)

# =========================
# LOAD DATASET
# =========================
dataset = load_dataset("go_emotions", split="train")

texts = dataset["text"]
labels = dataset["labels"]

if MAX_SAMPLES:
    texts = texts[:MAX_SAMPLES]
    labels = labels[:MAX_SAMPLES]

print(f"Samples: {len(texts)}")

# =========================
# EMBEDDINGS (BATCHED)
# =========================
X = []

for i in tqdm(range(0, len(texts), BATCH_SIZE)):
    batch = texts[i:i + BATCH_SIZE]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=batch
    )

    for item in response.data:
        X.append(item.embedding)

X = np.array(X)

# =========================
# LABELS (MULTI-HOT)
# =========================
y = np.zeros((len(labels), NUM_LABELS))

for i, labs in enumerate(labels):
    for lab in labs:
        y[i, lab] = 1

# =========================
# SAVE
# =========================
np.save("X_embeddings.npy", X)
np.save("y_labels.npy", y)

print("✅ Embeddings & labels saved")
