from infrastructure.llm.LLMFactory import LLMProviderFactory
from helpers.settings import get_settings

settings = get_settings()
llm_factory = LLMProviderFactory(settings)
llm = llm_factory.create_llm()

response = llm.invoke("Write a short song for kids")
print(response.content[0]['text'])