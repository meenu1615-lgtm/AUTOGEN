from dotenv import load_dotenv
load_dotenv()
from autogen_ext.models.openai import OpenAIChatCompletionClient
model_client= OpenAIChatCompletionClient(model = "gpt-4o-mini")
print("Model client is ready:",model_client)