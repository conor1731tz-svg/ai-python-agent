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






    def _send_request(self, system_text, user_text, temperature=0.3):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": user_text}
                ],
                temperature=temperature,
                max_tokens=1500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Произошла ошибка при обращении к нейросети: {str(e)}"







    def explain_concept(self, topic):
        system_prompt = (
            "Ты — опытный преподаватель Python. Объясни студенту тему кратко, "
            "но понятно. Приведи один простой пример. Не давай готовых решений сложных задач, "
            "только теорию и базовый синтаксис."
        )
        user_prompt = f"Объясни тему: {topic}"
        return self._send_request(system_prompt, user_prompt, temperature=0.2)







    def review_code(self, code_snippet, ast_info=""):
        system_prompt = (
            "Ты — преподаватель Python. Твоя задача — проверить код студента. "
            "Сначала скажи, что код делает. Затем укажи на ошибки (если есть). "
            "Не пиши исправленный код целиком, просто подскажи, что нужно изменить. "
            "Будь вежливым и поддерживающим."
        )
        user_prompt = f"Вот код студента:\n```python\n{code_snippet}\n```\n"
        if ast_info:
            user_prompt += f"Результат автоматического разбора:\n{ast_info}"

        return self._send_request(system_prompt, user_prompt, temperature=0.4)







    def generate_task(self, level="beginner"):
        system_prompt = (
                "Ты — методист по Python. Придумай одно небольшое практическое задание "
                "для студента. Уровень сложности: " + level + ". "
                                                              "Задание должно быть четким и выполнимым за 5-10 минут."
        )
        user_prompt = "Сгенерируй задание на тему 'Списки'."
        return self._send_request(system_prompt, user_prompt, temperature=0.7)