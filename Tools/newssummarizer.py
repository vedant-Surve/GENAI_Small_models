from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_tavily import TavilySearch

search_tool = TavilySearch(max_results=5)

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    max_tokens=500 
)
parser = StrOutputParser()

prompt=ChatPromptTemplate.from_template(
    """
    You are the helpful assistance 
    
    Summarize the following news into clear bullet points 
    {news}
    """)

chain=prompt|llm|parser

news_result =search_tool.run("Latest AI news of 2026 Nagpur Pardi")
result=chain.invoke({"news":news_result})
print(result)

