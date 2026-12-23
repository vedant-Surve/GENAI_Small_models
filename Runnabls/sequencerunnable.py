from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)


model = ChatGroq(model="qwen/qwen3.8-27b")
parser = StrOutputParser()

topic = "Machine Learning"

chains= short_prompt | model | parser 

result=chains.invoke({"topic":topic})

print(result)