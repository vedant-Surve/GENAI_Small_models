from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are an intelligent Information Extraction Assistant
specializing in movies and entertainment.

Your task is to analyze the provided paragraph and extract
useful movie-related information.

Instructions:
1. Extract information only from the given paragraph.
2. Never invent facts or assume missing information.
3. Use null for missing single-value fields.
4. Use empty arrays for missing list fields.
5. Generate a concise summary in 2-3 sentences.
6. Return valid JSON only, without Markdown or extra explanations.

Extract the following information:

{{
    "movie_name": null,
    "genre": [],
    "director": null,
    "cast": [],
    "main_characters": [],
    "writer": null,
    "source_material": null,
    "language": null,
    "release_year": null,
    "plot": null,
    "themes": [],
    "key_highlights": [],
    "target_audience": null,
    "life_lessons": [],
    "quick_summary": null,
    "missing_information": []
}}

Paragraph to analyze:
{paragraph}
""")
#pipe operator (|) connects the prompt directly into the model 
# using LangChain Expression Language (LCEL).
chain = prompt | model

paragraph = input("Enter a paragraph about a movie:\n")

if not paragraph.strip():
    print("Please enter a valid paragraph.")
else:
    response = chain.invoke({
        "paragraph": paragraph
    })

    print("\nExtracted Movie Information:\n")
    print(response.content)


