import json
from groq import Groq
from src.config import GROQ_API_KEY, MODERATION_MODEL


class Moderator:
    def __init__(self, prompt_path: str = "src/prompts/moderator.txt"):
        self._client = Groq(api_key=GROQ_API_KEY)
        self._system_prompt = self._load_prompt(prompt_path)

    @staticmethod
    def _load_prompt(prompt_path: str) -> str:
        with open(prompt_path) as f:
            return f.read()

    def moderate(self, question: str) -> dict:
        completion = self._client.chat.completions.create(
            model=MODERATION_MODEL,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
        )

        result = json.loads(completion.choices[0].message.content)

        return result