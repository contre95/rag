#!/usr/bin/env python3

# rag_text.py
# This script sets up a text-only RAG pipeline using Ollama, LangChain, and ChromaDB,
# for loading and processing text files.

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.agents import create_agent
from langchain.tools import tool
import sys

EMBEDDING_MODEL="nomic-embed-text:latest"

# Main RAG setup function
def setup_rag(folder_path, model_name="qwen3:latest", persist_dir="./chroma_db"):
    # Load documents from all text files in folder
    loader = DirectoryLoader(folder_path, glob="**/*.json", loader_cls=TextLoader)
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # Embeddings and vector store
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma.from_documents(
        chunks, embeddings, persist_directory=persist_dir
    )

    # Retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # Define the retrieval tool
    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str):
        """Retrieve information to help answer a query."""
        retrieved_docs = retriever.invoke(query)
        serialized = "\n\n".join(
            (f"Source: {doc.metadata}\nContent: {doc.page_content}")
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs

    tools = [retrieve_context]

    # Create the agent
    model = ChatOllama(model=model_name)
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="You are a helpful assistant. Use the retrieve_context tool to answer questions based on provided context.",
    )

    return agent


# Example usage
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: ./rag_text.py <folder_with_texts> <model_name>")
        sys.exit(1)

    folder_path = sys.argv[1]
    model_name = sys.argv[2]

    # Setup the RAG chain
    qa_chain = setup_rag(folder_path, model_name)

    # Query example
    query = "What is the main topic discussed in the documents?"
    response = qa_chain.invoke({"messages": [{"role": "user", "content": query}]})
    print("Response:", response)
