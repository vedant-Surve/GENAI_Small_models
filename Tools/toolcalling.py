from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain.tools import tool 
from rich import print


#creating  a tool
@tool
def get_length(statement:str)->int :
    """This tool will returns the no. of charactrs in a given statement"""
    return len(statement)

llm= ChatGroq(model="qwen/qwen3.8-27b")

#tool binding
llm_with_tool=llm.bind_tools([get_length])

result=llm.invoke("Hello")
print(result.content)
print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
res=llm_with_tool.invoke("hello")
print(res)