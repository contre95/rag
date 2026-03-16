#!/usr/bin/env python3

# rag_txt.py
# This script sets up a multi-format RAG pipeline using Ollama, LangChain, and ChromaDB,
# for loading and processing TXT and JSON files.

from langchain_community.document_loaders import DirectoryLoader, TextLoader, JSONLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.agents import create_agent
from langchain.tools import tool
import sys
import os
import json
from functools import partial

EMBEDDING_MODEL = "nomic-embed-text:latest"


# Main RAG setup function
def setup_rag(folder_path, model_name="qwen3:latest", persist_dir="./chroma_db"):
    # Check if folder_path is a directory or a file
    if os.path.isdir(folder_path):
        # Load documents from all TXT and JSON files in folder
        txt_loader = DirectoryLoader(
            folder_path, glob="**/*.txt", loader_cls=TextLoader
        )
        json_loader = DirectoryLoader(
            folder_path,
            glob="**/*.json",
            loader_cls=partial(JSONLoader, jq_schema=".", text_content=False),
        )
        txt_documents = txt_loader.load()
        json_documents = json_loader.load()
        documents = txt_documents + json_documents
    elif os.path.isfile(folder_path):
        # Load single file based on extension
        _, ext = os.path.splitext(folder_path)
        if ext == ".txt":
            loader = TextLoader(folder_path)
            documents = loader.load()
        elif ext == ".json":
            loader = JSONLoader(
                file_path=folder_path, jq_schema=".", text_content=False
            )
            documents = loader.load()
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    else:
        raise ValueError(f"Path {folder_path} is neither a file nor a directory")

    # Convert dict page_content to string for JSON documents
    for doc in documents:
        if isinstance(doc.page_content, dict):
            doc.page_content = json.dumps(doc.page_content, indent=2)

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
        print("Usage: ./rag_txt.py <folder_with_files> <model_name>")
        sys.exit(1)

    folder_path = sys.argv[1]
    model_name = sys.argv[2]

    # Setup the RAG chain
    qa_chain = setup_rag(folder_path, model_name)

    # Query example
    query = "What's the relation between Lucas and Anoux? "
    response = qa_chain.invoke({"messages": [{"role": "user", "content": query}]})
    print(response["messages"][-1].content)
