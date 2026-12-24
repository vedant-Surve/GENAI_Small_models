
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from rich import print

@tool
def get_length(statement: str) -> int:
    """Returns the number of characters in a statement."""
    return len(statement)

llm = ChatGroq(model="qwen/qwen3.8-27b")

llm_with_tool = llm.bind_tools([get_length])

# Step 1: Ask the question
messages = [
    ("user", "How many characters are in the word 'hello'?")
]

res = llm_with_tool.invoke(messages)

# Step 2: Execute requested tools
if res.tool_calls:

    messages.append(res)

    for tool_call in res.tool_calls:

        tool_result = get_length.invoke(tool_call["args"])

        # Step 3: Return the result with the matching tool call ID
        messages.append(
            ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            )
        )

    # Step 4: Get the final response
    final_response = llm_with_tool.invoke(messages)

    print(final_response.content)
