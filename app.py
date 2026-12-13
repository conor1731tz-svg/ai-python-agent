from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llm_client import PythonTutorAgent

app = FastAPI()
templates = Jinja2Templates(directory="templates")
agent = PythonTutorAgent()

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/chat")
async def chat(request: ChatRequest):
    reply = agent.ask(request.message)
    return {"reply": reply}