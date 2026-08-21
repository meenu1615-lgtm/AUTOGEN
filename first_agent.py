import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    assistant = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message="You are a friendly helper, keep answers short.",
    )

    result = await assistant.run(task="Give me one fun fact about the moon.")

    # 1. Total number of messages
    print(f"Total messages exchanged: {len(result.messages)}\n")

    # 2. Iterate through all messages to show sender and content
    for idx, msg in enumerate(result.messages, start=1):
        print(f"[{idx}] Sender: {msg.source}")
        print(f"Content: {msg.content}\n")


if __name__ == "__main__":
    asyncio.run(main())