
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from rich import print
from langchain_core.messages import HumanMessage



@tool
def get_length(statement: str) -> int:
    """Returns the number of characters in a statement."""
    return len(statement)

tools={
    "get_length":get_length
}
llm = ChatGroq(model="qwen/qwen3.8-27b")

llm_with_tool = llm.bind_tools([get_length])

message_history=[]
prompt=input("YOU::")

query=HumanMessage(prompt)
message_history.append(query)
#print(message_history)

result=llm_with_tool.invoke(message_history)
message_history.append(result)

if result.tool_calls:
    tool_name=result.tool_calls[0]["name"]
    tool_msg=tools[tool_name].invoke(result.tool_calls[0])
    message_history.append(tool_msg)  
    
    
result=llm_with_tool.invoke(message_history)
print(result.content)