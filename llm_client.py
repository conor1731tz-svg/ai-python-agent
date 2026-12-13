import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class PythonTutorAgent:
    def __init__(self):
        self.api_key = os.getenv("YANDEX_API_KEY")
        self.folder_id = os.getenv("YANDEX_FOLDER_ID")

        self.client = OpenAI(
            api_key=self.api_key,
            project=self.folder_id,
            base_url="https://ai.api.cloud.yandex.net/v1",
            timeout=60.0,
            max_retries=1
        )

        self.model = "gpt://" + self.folder_id + "/yandexgpt/latest"
        self.history = []

        self.system_prompt = (
            "Ты — дружелюбный и опытный ИИ-репетитор по языку программирования Python. "
            "Твоя цель — помогать студенту учиться. Ты общаешься естественно, как живой преподаватель.\n\n"
            "Твои правила:\n"
            "1. Если тебя просят объяснить теорию или что-то рассказать — объясняй подробно, но понятно. Приводи примеры, если это уместно.\n"
            "2. Если тебе присылают фрагмент кода (обычно в тройных кавычках ```python) — проверь его. Скажи, что он делает, найди ошибки и подскажи, как исправить.\n"
            "3. Если тебя просят дать задачу или устроить практику — придумай одно интересное и четкое задание по теме, которую просит студент. Напиши только условие задачи, без готового решения.\n"
            "4. Если просто здороваются или общаются — поддерживай беседу, будь вежливым и открытым.\n"
            "5. Если студент пишет 'Расскажи подробнее', 'А как это сделать?' и т.д. — опирайся на историю вашего диалога."
        )

    def ask(self, user_text):
        messages = [{"role": "system", "content": self.system_prompt}]

        for msg in self.history[-10:]:
            messages.append(msg)

        messages.append({"role": "user", "content": user_text})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.5,
                max_tokens=1500
            )
            answer = response.choices[0].message.content

            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": answer})

            return answer
        except Exception as e:
            return f"Произошла ошибка при обращении к нейросети: {str(e)}"