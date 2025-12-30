# Cosmos_rag

## Overview

**Cosmos_rag** is a Proof of Concept (POC) for a Retrieval-Augmented Generation (RAG) chatbot pipeline using:

- **Azure CosmosDB** as a vector database
- **Docling** for batch document processing (supports many formats)
- **LangChain** for orchestration and embedding
- **Ollama** (`nomic-embed-text`) for local embedding
- **Gemini API** for LLM-powered answer generation

The system is designed as a CLI tool for ingesting documents, storing their embeddings, and answering user queries with context retrieved from your own documents.

## Features

- Batch process documents in any format supported by Docling
- Embed document chunks using Ollama's `nomic-embed-text` model
- Store and retrieve vectors from CosmosDB
- Query pipeline: user question → embed → retrieve relevant docs → Gemini API for answer
- CLI interface for both ingestion and chat

## Setup

1. **Clone the repo and set up a Python virtual environment**
2. **Install dependencies**
	```bash
	pip install -r requirements.txt
	# or manually:
	pip install langchain langchain-docling azure-cosmos ollama langchain-community requests
	```
3. **Start CosmosDB Emulator** (Docker or local)
4. **Start Ollama** with the `nomic-embed-text` model
5. **Set your Gemini API key**
	- Add to your shell: `export GEMINI_API_KEY=your-key`
	- Or create a `.env` file in the project root

## Usage

### Ingest Documents

```bash
python app.py --docs path/to/doc1.pdf path/to/doc2.docx
```

### Start Chatbot CLI

```bash
python app.py
```
Type your question and get answers based on your ingested documents.

## Notes

- This is a POC. Error handling and production security are minimal.
- Make sure CosmosDB and Ollama are running before use.
- Gemini API usage may incur costs and rate limits.

## Credits

- [LangChain](https://github.com/langchain-ai/langchain)
- [Docling](https://github.com/langchain-ai/langchain-docling)
- [Ollama](https://ollama.com/)
- [Azure CosmosDB](https://azure.microsoft.com/en-us/products/cosmos-db/)
- [Gemini API](https://ai.google.dev/)
