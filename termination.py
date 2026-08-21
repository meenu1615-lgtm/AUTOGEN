import asyncio
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket resource warnings on exit
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load OPENAI_API_KEY from .env
load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 1. Define the agents
    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        system_message="Write a short thank you note. Improve it if asked.",
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message="If the note is polite and well-written, reply APPROVE. Otherwise, suggest one concise change.",
    )

    # 2. Set termination conditions
    stop = TextMentionTermination("APPROVE") | MaxMessageTermination(6)

    # 3. Create the team
    team = RoundRobinGroupChat([writer, reviewer], termination_condition=stop)

    # 4. Run the task
    result = await team.run(task="Write a thank you note to a teacher.")

    # 5. Output the chat transcript and metadata
    for msg in result.messages:
        print(f"\n--- {msg.source} ---\n{msg.content}")

    print("\n" + "=" * 40)
    print("Total Messages:", len(result.messages))
    print("Why it stopped:", result.stop_reason)


if __name__ == "__main__":
    asyncio.run(main())