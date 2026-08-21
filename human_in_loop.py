import asyncio
import warnings
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Suppress trailing socket cleanup warnings on Windows
warnings.filterwarnings("ignore", category=ResourceWarning)

# Load environment variables (.env)
load_dotenv()


async def main():
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    assistant = AssistantAgent(
        name="assistant",
        model_client=model_client,
        system_message=(
            "You help plan a small party. Ask the user short, single questions to gather details "
            "and suggest ideas. Tell the user they can type 'DONE' anytime to finish."
        ),
    )

    user = UserProxyAgent(name="user")

    # Stop conversation when either party types 'DONE'
    team = RoundRobinGroupChat(
        [assistant, user],
        termination_condition=TextMentionTermination("DONE"),
    )

    # Run and stream the interactive terminal chat
    await Console(team.run_stream(task="Help me plan a birthday party."))


if __name__ == "__main__":
    asyncio.run(main())