##This is used when we want to downlad whole model from HuggingFace in your computer

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="inclusionAI/Ling-3.0-tiny",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 10,
        "do_sample": False,
        "repetition_penalty": 1.03,
    }
)

chat_model = ChatHuggingFace(llm=llm)

response = chat_model.invoke("Explain AI in simple words")
print(response.content)
