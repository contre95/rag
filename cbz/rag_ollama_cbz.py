#!/usr/bin/env python3

# rag_with_cbz_multimodal.py
# This script sets up a multimodal RAG pipeline using Ollama, LangChain, and ChromaDB,
# with support for loading and processing CBZ files via PyMuPDF and OCR.
# Adds multimodal support by using LLaVA to generate image descriptions for each page.

import fitz  # PyMuPDF for CBZ handling
import base64
from io import BytesIO
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.agents import create_agent
from langchain.tools import tool
import sys
import os
import glob


# Function to extract text and image description from CBZ with OCR fallback and LLaVA description
def extract_content_from_cbz(cbz_path, ocr_lang="eng", vision_model="qwen2.5vl:latest"):
    doc = fitz.open(cbz_path)
    extracted_contents = []
    llm = ChatOllama(model=vision_model)  # Multimodal model for image description

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)

        # Extract native text if any
        text = page.get_text("text").strip()  # type: ignore[attr-defined]

        # OCR if no text
        if not text:
            textpage = page.get_textpage_ocr(language=ocr_lang)
            text = textpage.extractText()
            print(f'DEBUG: {text}')

        # Render page as image for multimodal description
        pix = page.get_pixmap(dpi=150)
        img_byte_arr = BytesIO(pix.tobytes("png"))
        img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode("utf-8")

        # Generate image description using LLaVA
        prompt = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this comic book page in detail, including panels, characters, actions, and any text or dialogue.",
                    },
                    {
                        "type": "image_url",
                        "image_url": f"data:image/png;base64,{img_base64}",
                    },
                ],
            }
        ]
        response = llm.invoke(prompt)
        description = response.content  # Assuming response has content attribute

        # Combine text and description
        combined_content = (
            f"Page {page_num + 1}:\nOCR Text: {text}\nImage Description: {description}"
        )
        extracted_contents.append(combined_content)

    doc.close()
    return "\n\n".join(extracted_contents)


# Custom LangChain loader for CBZ files with multimodal support
class MultimodalCBZLoader:
    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        content = extract_content_from_cbz(self.file_path, vision_model="llava:latest")
        return [Document(page_content=content, metadata={"source": self.file_path})]


# Main RAG setup function
def setup_rag(folder_path, model_name="llama3.1:8b", persist_dir="./chroma_db"):
    # Load documents with multimodal processing from all CBZ files in folder
    cbz_files = glob.glob(os.path.join(folder_path, "*.cbz"))
    documents = []
    for cbz_file in cbz_files:
        loader = MultimodalCBZLoader(cbz_file)
        documents.extend(loader.load())

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # Embeddings and vector store (using text embeddings on combined content)
    embeddings = OllamaEmbeddings(model=model_name)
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
        print("Usage: ./rag_ollama_cbz.py <folder_with_cbzs> <model_name>")
        sys.exit(1)

    folder_path = sys.argv[1]
    model_name = sys.argv[2]

    # Setup the RAG chain (assumes Ollama is running with llava pulled)
    qa_chain = setup_rag(folder_path, model_name)

    # Query example
    query = "What happens in the comic? Describe the visuals."
    response = qa_chain.invoke({"messages": [{"role": "user", "content": query}]})[
        "output"
    ]
    print("Response:", response)
