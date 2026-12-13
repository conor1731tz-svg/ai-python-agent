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

    def _send_request(self, system_text, user_text, temperature=0.3):
        messages = [{"role": "system", "content": system_text}]

        for msg in self.history[-10:]:
            messages.append(msg)

        messages.append({"role": "user", "content": user_text})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=1500
            )
            answer = response.choices[0].message.content

            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": answer})

            return answer
        except Exception as e:
            return f"Произошла ошибка при обращении к нейросети: {str(e)}"

    def explain_concept(self, topic):
        system_prompt = (
            "Ты — дружелюбный и опытный преподаватель Python. Твоя цель — помогать студенту "
            "изучать язык. Отвечай подробно, но понятно. Если тебя спрашивают о теории или "
            "просто здороваются, отвечай естественно. Не нужно каждый раз пихать примеры кода, "
            "если человек этого не просит."
        )
        return self._send_request(system_prompt, topic, temperature=0.5)

    def review_code(self, code_snippet, ast_info=""):
        system_prompt = (
            "Ты — преподаватель Python. Твоя задача — проверить код студента. "
            "Сначала скажи, что код делает. Затем укажи на ошибки (если есть). "
            "Будь вежливым и поддерживающим. Если код правильный, похвали студента."
        )
        user_prompt = f"Вот код студента:\n```python\n{code_snippet}\n```\n"
        if ast_info:
            user_prompt += f"Результат автоматического разбора:\n{ast_info}"

        return self._send_request(system_prompt, user_prompt, temperature=0.4)

    def generate_task(self, topic="основы Python"):
        system_prompt = (
            "Ты — методист по Python. Придумай одно интересное практическое задание "
            "для студента по указанной теме. Задание должно быть четким и выполнимым за 5-10 минут. "
            "Напиши только условие задачи, без решения."
        )
        user_prompt = f"Сгенерируй задание на тему: {topic}."
        return self._send_request(system_prompt, user_prompt, temperature=0.7)