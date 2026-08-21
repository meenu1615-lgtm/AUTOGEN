import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    agent = AssistantAgent(
        name="story_teller",
        model_client=model_client,
        system_message="You tell very short, fun stories.",
    )

    # Stream the output directly to the terminal using Console
    await Console(
        agent.run_stream(task="Tell a 3-sentence story about a brave cat.")
    )


if __name__ == "__main__":
    asyncio.run(main())