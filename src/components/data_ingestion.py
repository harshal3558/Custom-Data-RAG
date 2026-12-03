import os
import sys
import re
import hashlib
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import fitz  # PyMuPDF
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    default_version: str = "1.0"
    default_access_level: str = "internal"
    default_language: str = "en"


class DataIngestion:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.ingestion_config = DataIngestionConfig()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _extract_pdf_doc_metadata(self, pdf_file_path: str) -> Dict[str, Any]:
        """Extract author, publication date, and document properties from PDF."""
        file_name = os.path.basename(pdf_file_path)
        abs_path = os.path.abspath(pdf_file_path)

        # Deterministic document_id from file path & size
        file_stat = os.stat(pdf_file_path)
        doc_hash_input = f"{pdf_file_path}_{file_stat.st_size}_{file_stat.st_mtime}"
        document_id = f"doc_{hashlib.sha256(doc_hash_input.encode('utf-8')).hexdigest()[:12]}"

        # Attempt to read PDF metadata via fitz
        author_or_creator = "Enterprise System"
        pub_date = None
        try:
            with fitz.open(pdf_file_path) as pdf_doc:
                pdf_meta = pdf_doc.metadata or {}
                raw_author = pdf_meta.get("author") or pdf_meta.get("creator")
                if raw_author and raw_author.strip():
                    author_or_creator = raw_author.strip()

                raw_date = pdf_meta.get("creationDate") or pdf_meta.get("modDate")
                if raw_date and len(raw_date) >= 10:
                    clean_date = re.sub(r"^[Dd]:", "", raw_date)[:8]
                    if len(clean_date) == 8 and clean_date.isdigit():
                        pub_date = f"{clean_date[:4]}-{clean_date[4:6]}-{clean_date[6:8]}"
        except Exception as e:
            logging.warning(f"Could not read native PDF metadata from {file_name}: {e}")

        if not pub_date:
            try:
                pub_date = datetime.fromtimestamp(file_stat.st_mtime).strftime("%Y-%m-%d")
            except Exception:
                pub_date = datetime.now().strftime("%Y-%m-%d")

        return {
            "document_id": document_id,
            "file_name": file_name,
            "file_path": abs_path,
            "author_or_creator": author_or_creator,
            "publication_date": pub_date,
        }

    def _enrich_chunk_metadata(
        self,
        chunk_text: str,
        chunk_index: int,
        total_chunks: int,
        raw_page_num: int,
        doc_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the complete enterprise metadata schema for a specific chunk."""
        document_id = doc_meta["document_id"]
        chunk_id = f"{document_id}_chunk_{chunk_index}"
        previous_chunk_id = f"{document_id}_chunk_{chunk_index - 1}" if chunk_index > 0 else None
        next_chunk_id = f"{document_id}_chunk_{chunk_index + 1}" if chunk_index < total_chunks - 1 else None

        page_number = int(raw_page_num) + 1 if isinstance(raw_page_num, int) else 1
        clean_text = " ".join(chunk_text.split())

        # 1. Heading hierarchy extraction
        headings = []
        for line in chunk_text.splitlines():
            line_s = line.strip()
            if line_s and (
                line_s.startswith("#")
                or re.match(r"^(Section|\d+\.|\bChapter\b|[A-Z\s]{4,})", line_s)
            ):
                headings.append(line_s[:70])
        if not headings:
            headings = [doc_meta["file_name"], f"Page {page_number}"]

        # 2. Chunk Summary: First informative sentence or compact excerpt
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if len(s.strip()) > 15]
        if sentences:
            chunk_summary = sentences[0]
            if len(chunk_summary) > 220:
                chunk_summary = chunk_summary[:217] + "..."
        else:
            chunk_summary = clean_text[:160] + ("..." if len(clean_text) > 160 else "")

        # 3. Keywords extraction
        stopwords = {
            "the", "and", "for", "with", "that", "this", "have", "from", "has", "are", "not",
            "who", "which", "will", "can", "each", "more", "also", "such", "into", "than",
            "were", "been", "these", "some", "their", "there", "they", "what", "when", "where",
            "then", "them", "about", "your", "under"
        }
        words = re.findall(r"\b[A-Za-z]{4,}\b", chunk_text.lower())
        freq = {}
        for w in words:
            if w not in stopwords:
                freq[w] = freq.get(w, 0) + 1
        top_keywords = sorted(freq, key=freq.get, reverse=True)[:5]

        # 4. Domain tags classification
        lower_c = chunk_text.lower()
        domain_tags = []
        if any(k in lower_c for k in ["contract", "section", "act", "court", "law", "legal", "liability", "compliance"]):
            domain_tags.append("Legal & Compliance")
        if any(k in lower_c for k in ["financial", "tax", "revenue", "budget", "cost", "invoice", "payment", "accounting"]):
            domain_tags.append("Finance")
        if any(k in lower_c for k in ["medical", "health", "doctor", "patient", "clinical", "hospital", "pharma"]):
            domain_tags.append("Healthcare & Medical")
        if any(k in lower_c for k in ["software", "code", "architecture", "api", "database", "system", "algorithm", "developer"]):
            domain_tags.append("Technology & Engineering")
        if not domain_tags:
            domain_tags.append("General Enterprise")

        # 5. Question variants generation
        subject = top_keywords[0].capitalize() if top_keywords else "this topic"
        secondary = top_keywords[1].capitalize() if len(top_keywords) > 1 else "the document"
        question_variants = [
            f"What information is provided regarding {subject}?",
            f"How does {subject} relate to {secondary}?",
            f"What does {doc_meta['file_name']} state on page {page_number} about {subject}?",
        ]

        return {
            # Document / File Fields
            "file_path": doc_meta["file_path"],
            "file_name": doc_meta["file_name"],
            "source_file": doc_meta["file_name"],  # backward compatibility
            "author_or_creator": doc_meta["author_or_creator"],
            "publication_date": doc_meta["publication_date"],
            "version": self.ingestion_config.default_version,
            "access_level": self.ingestion_config.default_access_level,
            "language": self.ingestion_config.default_language,
            # Structural Position Fields
            "document_id": document_id,
            "chunk_id": chunk_id,
            "previous_chunk_id": previous_chunk_id,
            "next_chunk_id": next_chunk_id,
            "heading_hierarchy": headings,
            "page_number": page_number,
            "page": page_number,  # backward compatibility
            "timestamp": None,
            # Retrieval & Enrichment Fields
            "chunk_summary": chunk_summary,
            "domain_tags": domain_tags,
            "keywords": top_keywords,
            "question_variants": question_variants,
        }

    def initiate_data_ingestion(self, pdf_file_path):
        logging.info("Entered the data ingestion method or component")
        try:
            if not os.path.exists(pdf_file_path):
                raise FileNotFoundError(f"Selected file {pdf_file_path} not found.")

            loader = PyMuPDFLoader(pdf_file_path)
            documents = loader.load()

            if not documents:
                logging.warning(f"No pages could be loaded from {pdf_file_path}")
                return []

            logging.info(f"Successfully loaded {len(documents)} pages from {pdf_file_path}")

            # Extract base document metadata
            doc_meta = self._extract_pdf_doc_metadata(pdf_file_path)

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
            )
            chunks = text_splitter.split_documents(documents)
            non_empty_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
            total_chunks = len(non_empty_chunks)

            # Enrich each chunk with full enterprise metadata schema
            for i, chunk in enumerate(non_empty_chunks):
                raw_page = chunk.metadata.get("page", 0)
                chunk.metadata = self._enrich_chunk_metadata(
                    chunk_text=chunk.page_content,
                    chunk_index=i,
                    total_chunks=total_chunks,
                    raw_page_num=raw_page,
                    doc_meta=doc_meta,
                )

            logging.info(
                f"Split documents into {total_chunks} non-empty chunks with size {self.chunk_size} "
                f"and enriched enterprise metadata."
            )

            return non_empty_chunks

        except Exception as e:
            raise CustomException(e, sys)
