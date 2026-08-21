import asyncio
import json
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load OPENAI_API_KEY from .env
load_dotenv()


async def main():
    # 1. Initialize the LLM client
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 2. Instantiate the new agent
    new_agent = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message="You are a helpful assistant with a good memory.",
    )

    # 3. Read the saved state from JSON
    with open("agent_state.json", "r") as f:
        saved_state = json.load(f)

    # 4. Restore the saved state into the new agent
    await new_agent.load_state(saved_state)

    # 5. Query the agent to recall the stored detail
    result = await new_agent.run(task="What is my favourite number?")
    print(result.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())