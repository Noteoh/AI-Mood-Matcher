from openai import OpenAI
import numpy as np
import joblib
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("MY_API_KEY")

# =========================
# CONFIG
# =========================
EMBEDDING_MODEL = "text-embedding-3-small"

# =========================
# INIT
# =========================
client = OpenAI(api_key=key)
model = joblib.load("emotion_svm.pkl")

# =========================
# PREDICT
# =========================
text = "I feel angry and confused today"

embedding = client.embeddings.create(
    model=EMBEDDING_MODEL,
    input=text
).data[0].embedding

embedding = np.array(embedding).reshape(1, -1)

pred = model.predict(embedding)[0]
emotion_ids = np.where(pred == 1)[0]

print("Text:", text)
print("Predicted emotion IDs:", emotion_ids)
