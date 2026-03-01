"""This script is responsible for processing text files, chunking the content, embedding it using OllamaEmbeddings, and ingesting it into a Chroma vector store.
The script reads text files from a specified folder, extracts relevant information, and stores the embeddings along with metadata such as source URL and title.
"""

from dotenv import load_dotenv
import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from uuid import uuid4
import shutil

load_dotenv()

class EmbeddingIngestion:

    def __init__(self, embedding_model, collection_name, database_location):
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        if os.path.exists(database_location):
            shutil.rmtree(database_location)
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=database_location,
        )

    @staticmethod
    def process_txt_lines(file_path) -> dict:
        """Process each JSON line and extract relevant information."""
        with open(file_path, encoding="utf-8") as f:
            text = f.read()
            return {"raw_text": text, "title": os.path.basename(file_path)}

    def iterate_text_files(self, folder_path):
        """Iterate through all text files in a folder and process them."""
        all_extracted = []
        
        for filename in os.listdir(folder_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(folder_path, filename)
                extracted = self.process_txt_lines(file_path)
                all_extracted.append(extracted)
        
        return all_extracted

    def chunk_embed_ingest(self):
        """Chunk, embed, and ingest the processed text lines into the vector store."""
        files_content = self.iterate_text_files(os.getenv("DATASET_STORAGE_FOLDER"))
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )

        for file_content in files_content:

            print(file_content['title'])

            texts = []
            texts = text_splitter.create_documents([file_content['raw_text']], metadatas=[{"title":file_content['title']}])

            uuids = [str(uuid4()) for _ in range(len(texts))]

            self.vector_store.add_documents(documents=texts, ids=uuids)

if __name__ == "__main__":
    embedding_ingestion = EmbeddingIngestion(
        embedding_model=os.getenv("EMBEDDING_MODEL"),
        collection_name=os.getenv("COLLECTION_NAME"),
        database_location=os.getenv("DATABASE_LOCATION")
    )
    embedding_ingestion.chunk_embed_ingest()