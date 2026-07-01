import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

PERSIST_DIR = "./storage"

def main():
    Settings.llm = Ollama(model="llama3.2", request_timeout=60.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

    if not os.path.exists(PERSIST_DIR):
        print("No local vectors found. Building new vector index...")

        # 1. Load documentation
        documents = SimpleDirectoryReader("data").load_data()

        # 2. Convert to vectors and store in memory
        index = VectorStoreIndex.from_documents(documents)

        # 3. CRITICAL: Serialize and save the memory cache to the './storage' folder
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print(f"Vectors safely saved to disk at '{PERSIST_DIR}'!")
    else:
        print("Found existing local vectors! Loading directly from disk (Skipping embedding process)...")

        # Re-build the storage context pointing to our local files
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)

        # Load the index without recalculating vectors
        index = load_index_from_storage(storage_context)

    # Query works exactly the same way
    query_engine = index.as_query_engine()
    response = query_engine.query("What is the budget for Project Alpha?")
    print(f"\n💡 Llama Response:\n{response}")
if __name__ == "__main__":
    main()
