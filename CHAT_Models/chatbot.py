from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=500
)

print("------------------- WELCOME TYPE 0 TO EXIT -------------------")

msg = [
    SystemMessage(content="You are a funny AI agent")
]

while True:
    prompt = input("\nYou : ").strip()
    if prompt == "0":
        print("\nCome Again Sir!!")
        break
    if not prompt:
        continue

    msg.append(HumanMessage(content=prompt))

    response = model.invoke(msg)

    msg.append(AIMessage(content=response.content))

    print(f"Bot : {response.content}")