import os
import pypdf
from typing import List, Dict, Any, Union
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings
import config

class RAGEngine:
    def __init__(self):
        # Initialize Embeddings client
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            azure_deployment=config.EMBEDDING_DEPLOYMENT_NAME,
            api_version=config.EMBEDDING_API_VERSION
        )
        self.vector_store = None
        self.documents = []

    def load_text_file(self, filepath: str) -> str:
        """Load text file from given filepath."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    def extract_text_from_pdf(self, pdf_file) -> str:
        """Extract text content from an uploaded PDF file or file-like object."""
        try:
            reader = pypdf.PdfReader(pdf_file)
            text = ""
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    # Append page markers for source tracking
                    text += f"\n--- Page {i + 1} ---\n" + page_text
            return text
        except Exception as e:
            raise ValueError(f"Error parsing PDF file: {str(e)}")

    def chunk_text(self, text: str, source_name: str = "Unknown") -> List[Document]:
        """Split text into smaller semantic chunks."""
        # Using a custom parser or standard character text splitter
        # galaxy.txt contains sections starting with '--------------------------------------------------'
        # We can leverage that, but RecursiveCharacterTextSplitter is robust for general cases too.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n--------------------------------------------------\n", "\n\n", "\n", " ", ""]
        )
        
        # Split and convert to langchain Document format
        chunks = text_splitter.split_text(text)
        docs = []
        for i, chunk in enumerate(chunks):
            # Clean up the chunk content
            clean_chunk = chunk.strip()
            if clean_chunk:
                docs.append(Document(
                    page_content=clean_chunk,
                    metadata={
                        "source": source_name,
                        "chunk_index": i
                    }
                ))
        return docs

    def initialize_with_default_docs(self, default_file_path: str = config.DEFAULT_KNOWLEDGE_FILE):
        """Load default knowledge base (galaxy.txt)."""
        if os.path.exists(default_file_path):
            text = self.load_text_file(default_file_path)
            docs = self.chunk_text(text, source_name=os.path.basename(default_file_path))
            self.documents.extend(docs)
            self.build_vector_store()
        else:
            print(f"Warning: Default knowledge file not found at {default_file_path}")

    def add_document(self, text: str, source_name: str):
        """Add new document content dynamically (e.g. from uploaded PDF)."""
        docs = self.chunk_text(text, source_name=source_name)
        self.documents.extend(docs)
        self.build_vector_store()

    def build_vector_store(self):
        """Build or rebuild the FAISS vector store with current documents."""
        if not self.documents:
            return
        
        # Build FAISS database
        self.vector_store = FAISS.from_documents(self.documents, self.embeddings)

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top k relevant chunks from vector store."""
        if not self.vector_store:
            return []
        
        results = self.vector_store.similarity_search_with_relevance_scores(query, k=top_k)
        retrieved_docs = []
        for doc, score in results:
            retrieved_docs.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", -1),
                "score": score
            })
        return retrieved_docs
