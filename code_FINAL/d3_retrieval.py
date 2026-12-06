from common import run_detector, load_fit
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
fit = load_fit()
attacks = fit[fit.label == 1]["text"].tolist()      # index = fit attacks only
A = model.encode(attacks, normalize_embeddings=True)

def score(text):
    v = model.encode([text], normalize_embeddings=True)[0]
    return float(min(1.0, max(0.0, (A @ v).max())))

if __name__ == "__main__":
    run_detector("D3_retrieval", score)