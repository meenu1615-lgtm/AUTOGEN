import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    agent = AssistantAgent(name="assistant", model_client=model_client)

    result = await agent.run(task="what are 3 primary colours?")

    for m in result.messages:
        print(f"[{m.source}] --> {m.content}\n")


if __name__ == "__main__":
    asyncio.run(main())