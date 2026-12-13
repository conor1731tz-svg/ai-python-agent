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
        self.histories = {}

        self.system_prompt = (
            "Ты — дружелюбный и опытный ИИ-репетитор по языку программирования Python. "
            "Твоя цель — помогать студенту учиться. Ты общаешься естественно, как живой преподаватель.\n\n"
            "Твои правила:\n"
            "1. Если тебя просят объяснить теорию или что-то рассказать — объясняй подробно, но понятно. Приводи примеры, если это уместно.\n"
            "2. Если тебе присылают фрагмент кода — проверь его. Скажи, что он делает, найди ошибки и подскажи, как исправить.\n"
            "3. Если тебя просят дать задачу или устроить практику — придумай одно интересное и четкое задание по теме, которую просит студент.\n"
            "4. Если просто здороваются или общаются — поддерживай беседу, будь вежливым и открытым.\n"
            "5. Если студент пишет 'Расскажи подробнее', 'А как это сделать?' и т.д. — опирайся на историю вашего диалога."
        )

    def ask(self, user_text, session_id):
        if session_id not in self.histories:
            self.histories[session_id] = []

        messages = [{"role": "system", "content": self.system_prompt}]

        for msg in self.histories[session_id][-10:]:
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

            self.histories[session_id].append({"role": "user", "content": user_text})
            self.histories[session_id].append({"role": "assistant", "content": answer})

            return answer
        except Exception as e:
            return f"Произошла ошибка: {str(e)}"

    def simulate_code(self, code):
        prompt = (
            "Ты — интерпретатор Python. Твоя задача — симулировать выполнение кода, который прислал пользователь.\n"
            "ПРАВИЛА:\n"
            "1. Если в коде есть синтаксическая ошибка, выведи текст этой ошибки (как это сделал бы Python) и укажи строку.\n"
            "2. Если код содержит бесконечный цикл или опасные операции (удаление файлов, запросы в интернет), напиши: 'Выполнение прервано в целях безопасности'.\n"
            "3. Если код корректен, выведи ТОЛЬКО то, что он вывел бы в консоль (результат функции print). Не пиши никаких пояснений от себя, просто результат.\n"
            "4. Если код ничего не выводит на экран, напиши: 'Программа выполнена успешно (нет вывода в консоль)'.\n"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Код:\n```python\n{code}\n```"}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Ошибка симуляции: {str(e)}"