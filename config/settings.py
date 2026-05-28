from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    GOOGLE_API_KEY: str

    MODEL_NAME: str = "gemini-2.5-flash"

    TEMPERATURE: float = 0.3

    MAX_TOKENS: int = 2048

    class Config:
        env_file = ".env"


settings = Settings()