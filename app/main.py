from fastapi import FastAPI
from app.api.routes import router
from contextlib import asynccontextmanager
from app.services.rag_service import ingest_semantic_knowledge_base

# @asynccontextmanager
# async def lifespan(app: FastAPI):
    
#     ingest_semantic_knowledge_base(force=False)
#     yield
app = FastAPI(title="GMSupport-Hybrid-Search") #lifespan=lifespan )

app.include_router(router) 


