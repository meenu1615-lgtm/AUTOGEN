import asyncio
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_core.memory import ListMemory, MemoryContent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load OPENAI_API_KEY from .env
load_dotenv()


async def main():
    # 1. Initialize the LLM client
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 2. Initialize and populate memory
    memory = ListMemory()
    await memory.add(
        MemoryContent(content="The user's name is Thiru.", mime_type="text/plain")
    )
    await memory.add(
        MemoryContent(content="The user loves cricket.", mime_type="text/plain")
    )

    # 3. Create the agent with memory attached
    agent = AssistantAgent(
        name="assistant",
        model_client=model_client,
        memory=[memory],
        system_message="You are a friendly assistant. Use your memory to personalize responses.",
    )

    # 4. Run the query
    result = await agent.run(
        task="What is my name, and suggest a sport I would enjoy?"
    )

    # 5. Output the response
    print(result.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())