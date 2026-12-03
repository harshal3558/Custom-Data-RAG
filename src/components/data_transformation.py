import os
import sys

# Resolve project root regardless of CWD
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
import numpy as np
import uuid
import mlflow
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from src.utils import get_embedding_model

# ── MLflow: set tracking URI at import time so MLflow never falls back ──
# to the deprecated ./mlruns file-store.  Reads MLFLOW_TRACKING_URI from
# env (e.g. DagsHub), otherwise uses a local SQLite file.
_mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")
try:
    mlflow.set_tracking_uri(_mlflow_uri)
except Exception as _me:
    logging.warning(f"MLflow set_tracking_uri failed ({_me}). Tracking disabled.")


@dataclass
class DataTransformationConfig:
    persist_directory: str = os.path.join(_PROJECT_ROOT, 'data', 'vector_store')
    collection_name: str = "pdf_documents"
    vector_size: int = 384


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()
        self.model_name = 'all-MiniLM-L6-v2'

    @property
    def model(self):
        return get_embedding_model(self.model_name)

    # ------------------------------------------------------------------
    # MLflow helpers — all failures are warnings, never exceptions
    # ------------------------------------------------------------------
    def _mlflow_start(self):
        """Start an MLflow run. Returns the active run context or None on failure."""
        try:
            mlflow.set_experiment("RAG_Indexing_Pipeline")
            if mlflow.active_run():
                mlflow.end_run()
            return mlflow.start_run()
        except Exception as me:
            logging.warning(f"MLflow start_run skipped: {me}")
            return None

    def _mlflow_log_params(self):
        try:
            mlflow.log_param("chunk_size", 1000)
            mlflow.log_param("chunk_overlap", 200)
            mlflow.log_param("model_name", self.model_name)
            mlflow.log_param("collection_name", self.config.collection_name)
            mlflow.log_param("vector_store", "Qdrant")
        except Exception as me:
            logging.warning(f"MLflow log_param skipped: {me}")

    def _mlflow_log_metrics(self, num_chunks, texts):
        try:
            mlflow.log_metric("num_chunks", num_chunks)
            mlflow.log_metric("avg_chunk_length", float(np.mean([len(t) for t in texts])))
        except Exception as me:
            logging.warning(f"MLflow log_metric skipped: {me}")

    def _mlflow_end(self):
        try:
            if mlflow.active_run():
                mlflow.end_run()
        except Exception as me:
            logging.warning(f"MLflow end_run skipped: {me}")

    # ------------------------------------------------------------------
    # Main method
    # ------------------------------------------------------------------
    def initiate_data_transformation(self, chunks, clear_existing: bool = True):
        logging.info("Initiating data transformation with Qdrant and MLflow tracking")
        try:
            if not chunks:
                logging.warning("No chunks provided for transformation. Skipping indexing.")
                return None

            # Start MLflow run (non-fatal if it fails)
            mlflow_run = self._mlflow_start()
            try:
                if mlflow_run:
                    self._mlflow_log_params()

                texts = [chunk.page_content for chunk in chunks]
                embeddings = self.model.encode(texts, show_progress_bar=True)

                os.makedirs(self.config.persist_directory, exist_ok=True)
                client = QdrantClient(path=self.config.persist_directory)

                try:
                    if clear_existing:
                        try:
                            if client.collection_exists(collection_name=self.config.collection_name):
                                client.delete_collection(collection_name=self.config.collection_name)
                                logging.info(f"Purged previous Qdrant collection '{self.config.collection_name}' for new document.")
                        except Exception as ce:
                            logging.info(f"Collection deletion handled: {ce}")

                    if not client.collection_exists(collection_name=self.config.collection_name):
                        client.create_collection(
                            collection_name=self.config.collection_name,
                            vectors_config=VectorParams(
                                size=self.config.vector_size,
                                distance=Distance.COSINE
                            )
                        )
                        logging.info(f"Created Qdrant collection '{self.config.collection_name}' with Cosine distance.")

                    points = []
                    for chunk, emb in zip(chunks, embeddings):
                        meta = dict(chunk.metadata) if hasattr(chunk, 'metadata') and chunk.metadata else {}
                        points.append(
                            PointStruct(
                                id=str(uuid.uuid4()),
                                vector=emb.tolist(),
                                payload={
                                    "page_content": chunk.page_content,
                                    "metadata": meta
                                }
                            )
                        )

                    # Batch indexing to avoid potential large payload issues
                    batch_size = 100
                    for i in range(0, len(points), batch_size):
                        end = min(i + batch_size, len(points))
                        client.upsert(
                            collection_name=self.config.collection_name,
                            points=points[i:end]
                        )

                    if mlflow_run:
                        self._mlflow_log_metrics(len(chunks), texts)

                    logging.info(f"Successfully indexed {len(chunks)} chunks into Qdrant and tracked with MLflow")
                    return self.config.persist_directory

                finally:
                    client.close()

            finally:
                self._mlflow_end()

        except Exception as e:
            raise CustomException(e, sys)
