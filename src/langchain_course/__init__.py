from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch
# gpt-5.4-mini
load_dotenv()

tavily = TavilyClient()

llm = ChatOpenAI(model="gpt-5.4-mini")
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)

def main() -> None:
    print("Hello from langchain-course!")

    result = agent.invoke(input={"messages": HumanMessage(content="What is the weather in HoChiMinh city at Vietnam")})

    print(result)


