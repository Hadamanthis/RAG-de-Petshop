from openai import OpenAI
import os
from dotenv import load_dotenv

class LLMClient:
    def __init__(self, system_prompt):
        self.messages = [{"role": "system", "content": system_prompt}]

        load_dotenv()

        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

    def call(self, user_input):
        self.messages.append({"role": "user", "content": user_input})

        response_raw = self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=self.messages
        )

        response = response_raw.choices[0].message.content

        self.messages.append({"role": "assistant", "content": response})

        return response