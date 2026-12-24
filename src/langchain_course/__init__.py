from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by the agent"""
    url: str = Field(description="the URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="the list of sources used to generate the answer")


# gpt-5.4-mini
load_dotenv()

tavily = TavilyClient()

llm = ChatOpenAI(model="gpt-5.4-mini")
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main() -> None:
    print("Hello from langchain-course!")

    result = agent.invoke(input={"messages": HumanMessage(content="What is the weather in HoChiMinh city at Vietnam")})

    print(result)


