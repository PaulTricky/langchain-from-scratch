import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

if __name__ == '__main__':
    loader = TextLoader("./mediumblog1.txt", encoding="utf-8")
    documents = loader.load()

    # Access the text content and metadata
    print(documents[0].page_content)
    print(documents[0].metadata)

    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
    )

    texts = text_splitter.split_documents(documents)

    print(f"Created {len(texts)} chunks")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )




    print("Ingesting...")

