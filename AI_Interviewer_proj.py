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

# Load OPENAI_API_KEY from .env
load_dotenv()


async def main():
    # 1. Initialize LLM client
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 2. Define the AI Interviewer Agent
    interviewer = AssistantAgent(
        name="interviewer",
        model_client=model_client,
        system_message=(
            "You are a professional technical interviewer. Follow this exact flow:\n"
            "1. Ask the candidate exactly ONE clear technical interview question.\n"
            "2. Wait for the candidate's answer.\n"
            "3. Once the candidate answers, provide concise feedback on their response, "
            "highlighting strengths and areas to improve.\n"
            "4. Conclude your response with the exact phrase: END OF INTERVIEW"
        ),
    )

    # 3. Define the Human in the Loop (UserProxyAgent)
    candidate = UserProxyAgent(
        name="candidate",
        description="A human candidate who types answers to interview questions.",
    )

    # 4. Set termination condition to trigger on the stop keyword
    termination = TextMentionTermination("END OF INTERVIEW")

    # 5. Build the Round-Robin Team
    team = RoundRobinGroupChat(
        participants=[interviewer, candidate],
        termination_condition=termination,
    )

    # 6. Start the interactive interview session in the terminal
    await Console(
        team.run_stream(task="Start the Python technical interview session.")
    )


if __name__ == "__main__":
    asyncio.run(main())