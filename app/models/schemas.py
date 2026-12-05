from pydantic import BaseModel, Field

class DocumentChunk(BaseModel):
    id: str
    text: str
    source: str
    chunk_index: int

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)

class IngestResponse(BaseModel):
    status: str
    files_processed: int
    chunks_upserted: int