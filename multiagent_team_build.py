import asyncio
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load environment variables (OPENAI_API_KEY)
load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 1. Define agents
    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        system_message="You write a short birthday message. Improve it if the reviewer asks.",
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message="Review the message. If it is good, reply with the single word APPROVE. Otherwise suggest one change.",
    )

    # 2. Set termination conditions (mentioning APPROVE or maximum 6 messages)
    stop = TextMentionTermination("APPROVE") | MaxMessageTermination(6)

    # 3. Create the team
    team = RoundRobinGroupChat([writer, reviewer], termination_condition=stop)

    # 4. Run the collaborative workflow
    result = await team.run(task="Write a warm birthday message for my friend Vicky.")

    # 5. Display the conversation transcript
    for m in result.messages:
        print(f"[{m.source}]: {m.content}\n")


if __name__ == "__main__":
    asyncio.run(main())