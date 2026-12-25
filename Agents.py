
from dotenv import load_dotenv
load_dotenv()

import os
import requests

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.text import Text
from rich import box
from rich import print
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from langchain.agents import create_agent


console = Console()

# -------------------- WEATHER TOOL --------------------

@tool
def get_weather(city: str) -> dict:
    """Get current weather of a city."""

    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    response = requests.get(url, params=params, timeout=10)

    if response.status_code != 200:
        return {"error": response.json().get("message", "Weather API error")}

    data = response.json()

    return {
        "city": data["name"],
        "temperature": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "weather": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }


# -------------------- NEWS TOOL --------------------

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def get_news(city: str) -> str:
    """Get latest news about a given city."""

    response = client.search(
        query=f"Latest news in {city}",
        topic="news",
        search_depth="basic",
        max_results=5
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title", "No title")
        content = r.get("content", "No description")
        url = r.get("url", "No URL")

        news_list.append(
            f"Title: {title}\n"
            f"Description: {content}\n"
            f"URL: {url}"
        )

    return "\n\n".join(news_list)


# -------------------- LLM SETUP --------------------

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    max_tokens=500
)

agent=create_agent(
    llm,
    tools=[get_news,get_weather],
    system_prompt="you are a helpful city agent assistance"
)

print("   @@@@@@@@@@@@@@@@@    CITY AGENT  @@@@@@@@@@@@@@@@@@@@@@@")
print("Type exit to quit")

chat_history = []

while True:
    user_input = input("YOU: ").strip()
    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    chat_history.append(HumanMessage(content=user_input))

    result = agent.invoke({
        "messages": chat_history
    })

    chat_history = result["messages"]

    print("BOT:", chat_history[-1].content)