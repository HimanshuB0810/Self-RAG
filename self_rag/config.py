import os

EMBEDDING_MODEL = "gemini-embedding-2-preview"
LLM_MODEL = "openai/gpt-oss-120b"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
RETRIEVAL_K = 4

TAVILY_MAX_RESULTS = 3
MAX_RETRIES_WEB_SEARCH = 2
MAX_ANSWER_RETRIES = 3
MAX_REWRITE_TRIES = 2


def validate_environment(require_tavily: bool = True) -> None:
    """Validate API keys required by the selected search mode."""
    required = ["GROQ_API_KEY", "GOOGLE_API_KEY"]
    if require_tavily:
        required.append("TAVILY_API_KEY")

    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise EnvironmentError(
            "Missing environment variables: " + ", ".join(missing)
        )
