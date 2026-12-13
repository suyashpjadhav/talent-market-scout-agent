import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_llm(cheap: bool = False) -> ChatGoogleGenerativeAI:
    """Build a ChatGoogleGenerativeAI client from environment variables."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Set it in your .env file (see .env.example)."
        )

    if cheap:
        model_name = os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    else:
        model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
    )
