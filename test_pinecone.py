from pinecone import Pinecone, ServerlessSpec
import os
import time
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = "medium-blogs-legacy-index"

index = pc.Index("medium-blogs-legacy-index")

index.upsert(
    vectors=[{
        "id": "test-1",
        "values": [0.1] * 1536,
        "metadata": {"text": "Hello Pinecone"}
    }]
)

print("SUCCESS!")