from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llm_client import PythonTutorAgent

app = FastAPI()
templates = Jinja2Templates(directory="templates")
agent = PythonTutorAgent()

class ChatRequest(BaseModel):
    message: str
    session_id: str

class CodeRequest(BaseModel):
    code: str

@app.get("/")
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/chat")
async def chat(request: ChatRequest):
    reply = agent.ask(request.message, request.session_id)
    return {"reply": reply}

@app.post("/run_code")
async def run_code(request: CodeRequest):
    result = agent.simulate_code(request.code)
    return {"result": result}