import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

base_dir = Path(__file__).resolve().parents[2]
knowledge_dir  = base_dir/"knowledge"

load_dotenv(base_dir/".env")

store_name = "GMStore"

base_url = "https://api.aicredits.in/v1/"
chat_model = "gpt-5.6-luna"
embedding_model = "text-embedding-3-small"

aicredits_api_key = os.getenv("aicredits_api_key")
pinecone_api_key = os.getenv("pinecone_api_key")
pinecone_index_name = os.getenv("pinecone_index_name")
pinecone_namespace = os.getenv("pinecone_namespace")

llm_client = OpenAI(base_url=base_url, api_key=aicredits_api_key)
pinecone_client = Pinecone(api_key=pinecone_api_key)
pinecone_index = pinecone_client.Index(pinecone_index_name)

