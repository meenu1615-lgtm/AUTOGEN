import asyncio
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load environment variables
load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        system_message="Write one short slogan. Improve it if asked.",
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message="If the slogan is catchy, reply APPROVE. Otherwise, suggest one change.",
    )

    stop_condition = TextMentionTermination("APPROVE") | MaxMessageTermination(6)

    team = RoundRobinGroupChat(
        [writer, reviewer], termination_condition=stop_condition
    )

    # First Run: Coffee Shop
    print("\n--- Task 1: Coffee Shop ---")
    await Console(team.run_stream(task="Create a slogan for a coffee shop."))

    # Reset the team state and agent memories
    await team.reset()

    # Second Run: Bakery (Starts fresh without Coffee Shop context)
    print("\n--- Task 2: Bakery (Fresh State) ---")
    await Console(team.run_stream(task="Create a slogan for a bakery."))


if __name__ == "__main__":
    asyncio.run(main())