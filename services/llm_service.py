from langchain_google_genai import ChatGoogleGenerativeAI
from config.settings import settings


class LLMService:

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.3,
        )

    def invoke(self, prompt: str):
        response = self.llm.invoke(prompt)
        return response.content


llm_service = LLMService()