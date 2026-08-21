import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    teacher = AssistantAgent(
        name="teacher",
        model_client=model_client,
        system_message="You are a kind teacher for 10 year old kids. Explain simply and use a short example.",
    )

    result = await teacher.run(
        task="explain what electricity is in 3 short sentences."
    )

    print(result.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())