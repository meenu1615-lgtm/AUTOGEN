import asyncio
from autogen_core.models import UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()  # Reads .env and sets os.environ automatically


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")
    reply = await model_client.create(
        [UserMessage(content="say hello in 3 words.", source="user")]
    )
    print(reply.content)


if __name__ == "__main__":
    asyncio.run(main())