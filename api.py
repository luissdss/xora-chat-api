import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from rag import build_index, generate_xora_response, generate_free_response

load_dotenv()

rag_index: list[dict] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_index
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    print("Construyendo índice RAG...")
    rag_index = build_index(client)
    print(f"Índice listo: {len(rag_index)} chunks")
    yield


app = FastAPI(lifespan=lifespan)

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

frontend_path = os.path.join(os.path.dirname(__file__), '..', 'frontend')
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")


class ChatRequest(BaseModel):
    message: str
    mode: str  # "xora" | "libre"
    history: list[dict] = []


@app.get("/health")
async def health():
    return {"status": "ok", "chunks": len(rag_index)}


@app.post("/chat")
async def chat(req: ChatRequest):
    if req.mode not in ("xora", "libre"):
        raise HTTPException(status_code=400, detail="mode debe ser 'xora' o 'libre'")

    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    if req.mode == "xora":
        reply = generate_xora_response(req.message, req.history, rag_index, client)
    else:
        reply = generate_free_response(req.message, req.history, client)

    return {"reply": reply}
