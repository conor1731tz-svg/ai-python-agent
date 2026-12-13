from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llm_client import PythonTutorAgent

app = FastAPI()
templates = Jinja2Templates(directory="templates")
agent = PythonTutorAgent()


class ChatRequest(BaseModel):
    message: str
    mode: str = "explain"


@app.get("/")
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/chat")
async def chat(request: ChatRequest):
    user_text = request.message
    mode = request.mode

    if mode == "explain":
        reply = agent.explain_concept(user_text)
    elif mode == "code":
        reply = agent.review_code(user_text)
    elif mode == "task":
        reply = agent.generate_task(user_text)
    else:
        reply = "Неизвестный режим."

    return {"reply": reply}