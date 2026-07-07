# scripts/test_db.py
from src.config import COLLECTION_NAME, CHROMA_DB_PATH, EMBEDDING_MODEL
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)

model = SentenceTransformer(EMBEDDING_MODEL)

questions = [
    "Quelle est la couleur du chat de Bob ?",
    "Comment s'appelle le chien d'Alice et de quoi a-t-il peur ?",
    "Combien de rebonds fait le record de ricochet de Fatou ?",
    "Que se passe-t-il pendant la Journée du Silence de Haute-Semelle ?",
    "Quel métier consiste à ranger le brouillard dans un bocal ?",
]

for q in questions:
    query_embedding = model.encode([q], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
    )
    print(f"\n Question : {q}")
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"  [{dist:.3f}] {doc}  (source: {meta['source']})")