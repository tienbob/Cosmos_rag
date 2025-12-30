import os
import sys
import shlex
import urllib3
import logging
import uuid
import re
from typing import List
from dotenv import load_dotenv 

# Azure Cosmos DB Imports
from azure.cosmos import CosmosClient, PartitionKey

# LangChain Imports
from langchain_docling import DoclingLoader
from langchain_ollama import OllamaEmbeddings
from langchain_azure_ai.vectorstores import AzureCosmosDBNoSqlVectorSearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

# --- 0. Configuration ---
logger = logging.getLogger("RAG_Bot")
logger.setLevel(logging.INFO)

# File Handler (Detailed Logs)
file_handler = logging.FileHandler("rag_chatbot.log", mode='a', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)

# Console Handler (Errors Only)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.ERROR)
console_handler.setFormatter(logging.Formatter('Error: %(message)s'))
logger.addHandler(console_handler)

logging.getLogger("azure").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
COSMOS_URL = "https://localhost:8081"
COSMOS_KEY = "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw=="
DB_NAME = "rag_database"
CONTAINER_NAME = "products"
EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIMENSIONS = 768

if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not set.")
    sys.exit(1)

session_store = {}

# --- Policies ---
VECTOR_EMBEDDING_POLICY = {
    "vectorEmbeddings": [
        {
            "path": "/embedding",
            "dataType": "float32",
            "distanceFunction": "cosine",
            "dimensions": EMBEDDING_DIMENSIONS
        }
    ]
}

INDEXING_POLICY = {
    "indexingMode": "consistent",
    "includedPaths": [{"path": "/*"}],
    "excludedPaths": [{"path": "/_etag/?"}],
    "vectorIndexes": [{"path": "/embedding", "type": "quantizedFlat"}]
}

# --- 1. Infrastructure ---

def get_cosmos_client():
    return CosmosClient(url=COSMOS_URL, credential=COSMOS_KEY, connection_verify=False)

def get_embeddings():
    return OllamaEmbeddings(model=EMBEDDING_MODEL)

def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5, max_retries=2)

def setup_cosmos_container():
    try:
        client = get_cosmos_client()
        database = client.create_database_if_not_exists(id=DB_NAME)
        database.create_container_if_not_exists(
            id=CONTAINER_NAME,
            partition_key=PartitionKey(path="/id"), 
            indexing_policy=INDEXING_POLICY,
            vector_embedding_policy=VECTOR_EMBEDDING_POLICY
        )
    except Exception as e:
        logger.error(f"Setup Error: {e}")

def reset_database():
    print("\nWARNING: This will delete ALL documents.")
    if input("Are you sure? (yes/no): ").lower() != "yes": return
    try:
        print("   Deleting container...")
        client = get_cosmos_client()
        database = client.get_database_client(DB_NAME)
        database.delete_container(CONTAINER_NAME)
        print("   Recreating container...")
        setup_cosmos_container()
        print("   Done. Please re-upload.")
    except Exception as e:
        print(f"   Error: {e}")

def get_vectorstore():
    # Pass empty policies to avoid parsing bugs in the library
    # The container is already created, so these are ignored by the DB anyway
    return AzureCosmosDBNoSqlVectorSearch(
        cosmos_client=get_cosmos_client(),
        embedding=get_embeddings(),
        database_name=DB_NAME,
        container_name=CONTAINER_NAME,
        create_container=False,
        vector_embedding_policy=VECTOR_EMBEDDING_POLICY,
        indexing_policy={}, 
        cosmos_container_properties={"partition_key": {"paths": ["/id"], "kind": "Hash"}},
        cosmos_database_properties={},
        vector_search_fields={
            "text_field": "content",
            "embedding_field": "embedding",
            "metadata_field": "metadata"
        }
    )

# --- 2. Data Cleaning ---

def clean_text(text: str) -> str:
    """Aggressive cleaning to remove headers and weird formatting."""
    if text.strip().lower() == "lucrezia":
        return ""
        
    # Normalize whitespace
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def load_and_process_documents(file_paths: List[str]):
    all_docs = []
    logger.info(f"Processing {len(file_paths)} files.")
    
    print("   Loading files...")
    for path in file_paths:
        clean_path = path.strip('"').strip("'")
        if not os.path.exists(clean_path):
            print(f"   Warning: Not found: {clean_path}")
            continue
            
        logger.info(f"Loading: {clean_path}")
        try:
            loader = DoclingLoader(file_path=clean_path) 
            docs = loader.load()
            
            for doc in docs:
                doc.metadata["source"] = os.path.basename(clean_path)
                doc.page_content = clean_text(doc.page_content)
            
            all_docs.extend(docs)
        except Exception as e:
            logger.error(f"Load error: {e}")

    if not all_docs:
        return []

    print("   Splitting text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    split_docs = splitter.split_documents(all_docs)
    
    # --- NOISE FILTER ---
    valid_docs = []
    for doc in split_docs:
        # Discard empty strings or very short chunks (likely page numbers/headers)
        if len(doc.page_content) > 100:
            doc.metadata["id"] = str(uuid.uuid4())
            valid_docs.append(doc)
    
    filtered_count = len(split_docs) - len(valid_docs)
    print(f"   Kept {len(valid_docs)} chunks (Filtered {filtered_count} noise chunks).")
    logger.info(f"Filtered {filtered_count} noise chunks.")
    
    return valid_docs

# --- 3. RAG Pipeline ---

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]

def create_rag_chain():
    llm = get_llm()
    vectorstore = get_vectorstore()
    
    # Retrieve more docs (15) so we can manually filter duplicates
    retriever = vectorstore.as_retriever(search_type="vector", search_kwargs={"k": 15})

    # 1. History Contextualization (Rewrites query based on chat history)
    context_q_system = """Given a chat history and the latest user question, 
    formulate a standalone question which can be understood without the chat history. 
    Do NOT answer the question, just reformulate it."""
    
    context_q_prompt = ChatPromptTemplate.from_messages([
        ("system", context_q_system),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = (
        context_q_prompt
        | llm
        | StrOutputParser()
        | (lambda x: (logger.info(f"Rewritten Query: {x}") or x))
        | retriever
    )

    # 2. Answer Generation Prompt
    qa_system = """You are an expert story analyst. 
    Use the provided context to answer the question.
    If the context contains multiple scenes, synthesize them.
    If you don't know, say "I can't find that specific detail."

    Context:
    {context}"""
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # 3. Dedup Logic (Manual Diversity Filter)
    def format_docs_dedup(docs):
        logger.info(f"--- FETCHED {len(docs)} RAW DOCS ---")
        seen = set()
        final_docs = []
        for i, doc in enumerate(docs):
            content = doc.page_content
            # Check overlap on first 50 chars to detect duplicates
            sig = content[:50]
            if sig not in seen:
                seen.add(sig)
                final_docs.append(content)
                page = doc.metadata.get('page_no', '?')
                logger.info(f"  [Use] Pg {page}: {content[:100]}...")
            
            # Limit to 6 good unique docs for the LLM context window
            if len(final_docs) >= 6:
                break
        
        return "\n\n".join(final_docs)

    # 4. Final Chain
    question_answer_chain = (
        RunnablePassthrough.assign(context=history_aware_retriever | format_docs_dedup)
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    # 5. History Wrapper
    rag_chain = RunnableWithMessageHistory(
        question_answer_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        # Output is automatically inferred as the string result
    )
    
    return rag_chain

# --- 4. Main Menu ---

def start_upload_flow():
    print("\n--- Upload Documents ---")
    user_input = input("File paths: ").strip()
    if user_input.lower() == 'back' or not user_input: return

    try:
        file_paths = shlex.split(user_input)
    except ValueError:
        print("Error parsing paths.")
        return

    chunks = load_and_process_documents(file_paths)
    if chunks:
        print(f"   Embedding {len(chunks)} chunks...")
        try:
            vectorstore = get_vectorstore()
            vectorstore.add_documents(chunks)
            print("   Success!")
        except Exception as e:
            print(f"   Upload Error: {e}")
            logger.error(f"DB Error: {e}")
    else:
        print("   No valid text found.")

def start_chat_flow():
    print("\n--- Chat Mode ---")
    session_id = str(uuid.uuid4())
    rag_chain = create_rag_chain()

    while True:
        try:
            query = input("\nYou: ").strip()
            if not query: continue
            if query.lower() == 'back': return
            if query.lower() in {'exit', 'quit'}: sys.exit(0)

            logger.info(f"User Input: {query}")
            print("Bot: ", end="", flush=True)
            
            # response is a clean string
            response = rag_chain.invoke(
                {"input": query},
                config={"configurable": {"session_id": session_id}}
            )
            
            print(f"{response}")
            
        except KeyboardInterrupt:
            return
        except Exception as e:
            print(f"\nError: {e}")

def main():
    setup_cosmos_container()
    while True:
        print("\n=== Gemini + Cosmos Memory RAG ===")
        print("1. Chat")
        print("2. Upload Docs")
        print("3. Reset DB (Do this if search is bad)")
        print("4. Exit")
        choice = input("\nSelect: ").strip()

        if choice == '1': start_chat_flow()
        elif choice == '2': start_upload_flow()
        elif choice == '3': reset_database()
        elif choice == '4': break

if __name__ == "__main__":
    main()