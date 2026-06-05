"""LangChain integration for thalam. — OpenAI-compatible AI gateway.

Provides ChatThalam (chat completions) and ThalamEmbeddings, both thin
wrappers around langchain-openai's ChatOpenAI / OpenAIEmbeddings pointed
at the thalam. API.

Quickstart:

    from langchain_thalam import ChatThalam

    llm = ChatThalam(model="deepseek/deepseek-v3.2")
    # API key auto-read from THALAM_API_KEY env var

    response = llm.invoke("Hello")
    print(response.content)
"""

from langchain_thalam.chat_models import ChatThalam
from langchain_thalam.embeddings import ThalamEmbeddings

__version__ = "0.1.0"

__all__ = [
    "ChatThalam",
    "ThalamEmbeddings",
    "__version__",
]
