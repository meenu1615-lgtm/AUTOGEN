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

# Load OPENAI_API_KEY from .env
load_dotenv()


async def main():
    # 1. Initialize client with corrected model name
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 2. Define the agents
    idea_agent = AssistantAgent(
        name="idea_agent",
        model_client=model_client,
        system_message="Suggest one simple business idea. Improve it if asked.",
    )

    critic = AssistantAgent(
        name="critic",
        model_client=model_client,
        system_message="If the idea is realistic and actionable, reply APPROVE. Otherwise, suggest one concise change.",
    )

    # 3. Define termination conditions
    stop_condition = TextMentionTermination("APPROVE") | MaxMessageTermination(6)

    # 4. Initialize group chat
    team = RoundRobinGroupChat([idea_agent, critic], termination_condition=stop_condition)

    # 5. Stream the dialogue to the terminal
    await Console(team.run_stream(task="Give me a small business idea for a college student."))


if __name__ == "__main__":
    asyncio.run(main())