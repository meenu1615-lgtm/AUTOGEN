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
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 1. Initialize original agent
    agent = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message="You are a helpful assistant with good memory.",
    )

    # 2. Give the agent information to remember
    print("--- Storing Memory ---")
    await agent.run(task="Remember that my favourite number is 7.")

    # 3. Save the agent state to a JSON file
    state = await agent.save_state()
    with open("agent_state.json", "w") as f:
        json.dump(state, f, indent=2)
    print("Agent state successfully saved to 'agent_state.json'.")

    # -------------------------------------------------------------
    # 4. Verification: Load the state into a brand-new agent
    # -------------------------------------------------------------
    print("\n--- Verifying Restored State in New Agent ---")
    with open("agent_state.json", "r") as f:
        saved_state = json.load(f)

    new_agent = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message="You are a helpful assistant with good memory.",
    )

    # Restore the state
    await new_agent.load_state(saved_state)

    # Ask the new agent to recall the stored detail
    response = await new_agent.run(task="What is my favourite number?")
    print("Agent Answer:", response.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())