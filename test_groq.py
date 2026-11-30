
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Check API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Send a test question
response = llm.invoke(
    "Explain what LangChain is in three simple sentences."
)

# Print AI response
print("\nGroq AI Response:")
print(response.content)
