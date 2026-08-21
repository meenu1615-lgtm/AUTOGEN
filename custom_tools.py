import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()


# Tool 1: Temperature conversion
def to_celsius(fahrenheit: float) -> float:
    """Convert a temperature from Fahrenheit to Celsius."""
    return round((fahrenheit - 32) * 5 / 9, 1)


# Tool 2: Week to days conversion
def week_to_days(weeks: int) -> int:
    """Return how many days are in the given number of weeks."""
    return weeks * 7


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    helper = AssistantAgent(
        name="helper",
        model_client=model_client,
        tools=[to_celsius, week_to_days],
        reflect_on_tool_use=True,
        system_message="You are a helpful assistant. Use your tools when needed.",
    )

    result = await helper.run(
        task="What is 98.6 Fahrenheit in Celsius? Also, how many days are in 3 weeks?"
    )

    print(result.messages[-1].content)


if __name__ == "__main__":
    asyncio.run(main())