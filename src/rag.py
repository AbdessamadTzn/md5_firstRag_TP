from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb

from src.config import (
    GROQ_API_KEY,
    LLM_MODEL,
    EMBEDDING_MODEL,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
)
from src.moderator_agent import Moderator


class RAG:
    def __init__(self, prompt_path: str = "src/prompts/rag_orchestrator.txt"):
        self._client = Groq(api_key=GROQ_API_KEY)
        self._moderator = Moderator()
        self._system_prompt = self._load_prompt(prompt_path)

        self._embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self._collection = chroma_client.get_collection(name=COLLECTION_NAME)

    @staticmethod
    def _load_prompt(prompt_path: str) -> str:
        with open(prompt_path) as f:
            return f.read()

    def _retrieve_chunks(self, question: str, n_results: int = 3) -> list[str]:
        query_embedding = self._embedding_model.encode(
            [question], normalize_embeddings=True
        ).tolist()
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
        )
        return results["documents"][0]

    def answer_question(self, question: str) -> str:
        moderation = self._moderator.moderate(question)
        if moderation.get("is_prompt_injection"):
            return "Je ne peux pas répondre à cette question."

        chunks = self._retrieve_chunks(question)
        chunks_text = "\n\n".join(chunks)
        system_prompt = self._system_prompt.replace("{{Chunks}}", chunks_text)

        completion = self._client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        )

        return completion.choices[0].message.content
