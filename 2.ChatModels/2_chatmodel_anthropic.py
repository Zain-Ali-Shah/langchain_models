from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model_name="claude-3-5-haiku-20241022")

result = model.invoke("What is the capital of United States")

print(result.content)