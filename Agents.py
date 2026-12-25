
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

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient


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

tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

llm_with_tool = llm.bind_tools(
    [get_weather, get_news]
)


# -------------------- TERMINAL UI --------------------

messages = []

console.print()

console.print(
    Panel(
        Text("CITY INTELLIGENCE SYSTEM", justify="center",
             style="bold cyan"),
        subtitle="[dim]AI Powered Weather & News Assistant[/dim]",
        border_style="cyan",
        box=box.DOUBLE
    )
)

console.print("[dim]Ask anything about a city's weather or latest news.[/dim]")
console.print("[dim]Type 'exit' to close the application.[/dim]\n")


# -------------------- MAIN LOOP --------------------

while True:

    user_input = Prompt.ask("[bold green]YOU[/bold green]")

    if user_input.lower().strip() == "exit":
        console.print(
            Panel("[bold yellow]Thank you for using City Intelligence System![/bold yellow]",
                  border_style="yellow")
        )
        break

    if not user_input.strip():
        continue

    messages.append(HumanMessage(content=user_input))

    while True:

        with console.status("[bold cyan]Agent is thinking...[/bold cyan]"):
            result = llm_with_tool.invoke(messages)

        messages.append(result)

        if not result.tool_calls:

            console.print(
                Panel(
                    str(result.content),
                    title="[bold magenta]AI AGENT[/bold magenta]",
                    border_style="magenta",
                    padding=(1, 2)
                )
            )
            break

        for tool_call in result.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            console.print()

            console.print(
                Panel(
                    f"[bold cyan]Tool:[/bold cyan] {tool_name}\n"
                    f"[bold cyan]Arguments:[/bold cyan] {tool_args}",
                    title="[bold yellow]TOOL REQUEST[/bold yellow]",
                    border_style="yellow"
                )
            )

            confirm = Confirm.ask(
                "[bold yellow]Approve tool execution?[/bold yellow]",
                default=False
            )

            if not confirm:

                tool_result = "Tool execution denied by user."

                console.print("[bold red]Tool execution denied.[/bold red]")

            else:

                try:
                    with console.status(
                        f"[bold green]Executing {tool_name}...[/bold green]"
                    ):
                        tool_result = tools[tool_name].invoke(tool_args)

                    console.print(
                        f"[bold green]✓ {tool_name} executed successfully[/bold green]"
                    )

                except Exception as e:
                    tool_result = f"Tool execution failed: {str(e)}"
                    console.print(f"[bold red]✗ {tool_result}[/bold red]")

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

    console.print()
