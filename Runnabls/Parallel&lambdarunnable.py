from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)

detailed_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail"
)

model = ChatGroq(model="qwen/qwen3.8-27b")
parser = StrOutputParser()

topic = "Machine Learning"

chains = RunnableParallel({
    "short": RunnableLambda(lambda x: x["short"])| short_prompt | model | parser,
    "detailed": RunnableLambda(lambda x: x["detailed"])|detailed_prompt | model | parser
})

result = chains.invoke({
    "short":{"topic":"Machine Learning"},
    "detailed":{"topic":"Deep Learning"}
})

print("=== SHORT EXPLANATION ===")
print(result["short"])

print("\n=== DETAILED EXPLANATION ===")
print(result["detailed"])