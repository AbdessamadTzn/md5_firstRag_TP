import os
from dotenv import load_dotenv
from src.exceptions import ConfigError

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

EMBEDDING_MODEL = "distiluse-base-multilingual-cased-v2"
LLM_MODEL = "openai/gpt-oss-120b"
MODERATION_MODEL = "openai/gpt-oss-safeguard-20b"

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_data")
COLLECTION_NAME = "phrases_absurdes"

CSV_PATH = "./data/05_corpus_rag.csv"