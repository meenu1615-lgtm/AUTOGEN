import warnings
import asyncio
from dotenv import load_dotenv
from duckduckgo_search import DDGS
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings
warnings.filterwarnings("ignore", category=ResourceWarning)

load_dotenv()


def web_search(query: str) -> str:
    """Search the web for the query and return the top results as text."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No Results Found"
        return "\n\n".join(f"{r['title']}\n{r['body']}" for r in results)


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    searcher = AssistantAgent(
        name="researcher",
        model_client=model_client,
        tools=[web_search],
        reflect_on_tool_use=True,
        system_message="Answer questions using the web_search tool. Keep answers short.",
    )

    result = await searcher.run(task="Who won the latest FIFA world cup? search the web.")
    print(result.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())