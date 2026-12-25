import os

from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-5.4-mini")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorStore = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"), embedding=embeddings)

retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

prompt_template =ChatPromptTemplate.from_template("""
  Answer the question based only on the following context:
  
  {context}
  
  Question: {question}
  
  Provide a detailed answer:
""")

def format_docs(docs):
  """Format retrieved documents into a single string"""
  return "\n\n".join(doc.page_content for doc in docs)

def retrieval_without_lcel(query: str):
  docs = retriever.invoke(query)

  context = format_docs(docs)

  messages = prompt_template.format_messages(context=context, question=query)

  response = llm.invoke(messages)

  return response.content


if __name__ == "__main__":
  query = "What is Pinecone in machine learning?"

  print(retrieval_without_lcel(query))

