from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

# load environment variables
class BotSettings(BaseSettings):
    EMBEDDING_MODEL: str
    COLLECTION_NAME: str
    DATABASE_LOCATION: str
    CHAT_MODEL: str
    MODEL_PROVIDER: str

BOT_SETTINGS = BotSettings()