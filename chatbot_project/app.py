from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from vector_store import VectorStoreManager
from prompts import BASE_PROMPT

app = FastAPI(title="LangChain Chatbot (Mini Project)")
vsm = VectorStoreManager("vectordb.faiss")  # file path for FAISS

class BuildRequest(BaseModel):
    rebuild: bool = False

class ChatRequest(BaseModel):
    query: str
    top_k: int = 4

@app.post('/build-index')
def build_index(req: BuildRequest):
    try:
        vsm.build_from_data_folder(rebuild=req.rebuild)
        return {"status":"ok", "message":"Index built/updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get('/list-docs')
def list_docs():
    return {"files_indexed": vsm.list_indexed_files()}

@app.post('/chat')
def chat(req: ChatRequest):
    if not req.query:
        raise HTTPException(status_code=400, detail="query cannot be empty")
    answer = vsm.chat(req.query, top_k=req.top_k)
    return {"answer": answer}
