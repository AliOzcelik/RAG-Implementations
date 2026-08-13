from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from config import Config

cfg = Config()


class InstructedOllamaEmbeddings(OllamaEmbeddings):
    """Qwen3-Embedding is trained asymmetrically: queries carry an instruction
    prefix, documents are embedded as-is."""

    instruction: str = cfg.query_instruction

    def embed_query(self, text):
        return super().embed_query(f"Instruct: {self.instruction}\nQuery: {text}")

    async def aembed_query(self, text):
        return await super().aembed_query(f"Instruct: {self.instruction}\nQuery: {text}")


def get_embeddings(model_name, ollama_url):
    embedding_model = InstructedOllamaEmbeddings(model=model_name, base_url=ollama_url)
    return embedding_model


def create_vector_store(documents, embedding_model, persist_directory, collection_name, collection_configuration):

    vector_store = Chroma.from_documents(documents=documents,
                                         embedding=embedding_model,
                                         persist_directory=persist_directory,
                                         collection_name=collection_name,
                                         collection_configuration=collection_configuration)
    return vector_store


def get_vector_store(persist_directory, collection_name, embedding_function):
    vector_store = Chroma(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_function=embedding_function,
    )
    return vector_store


def get_retriever(vector_store, search_kwargs):
    retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    return retriever