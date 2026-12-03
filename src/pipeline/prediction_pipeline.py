"""
prediction_pipeline.py — RAG Prediction Pipeline

Uses LLMGateway for LLM construction (single source of truth),
ConversationMemory for chat history, and cleans up duplicated
env-var loading / key-stripping that now lives in gateway.py.
Integrates MLflow Tracing via @mlflow.trace on core execution pathways.
"""
import os
import sys
import time
from typing import Optional, Any
import mlflow
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

from src.components.gateway import LLMGateway
from src.exception import CustomException
from src.logger import logging
from src.utils import get_embedding_model

load_dotenv()


class PredictionPipeline:
    def __init__(self, gateway: Optional[LLMGateway] = None):
        self.persist_directory = os.path.join('data', 'vector_store')
        self.collection_name = "pdf_documents"
        self.embedding_model_name = 'all-MiniLM-L6-v2'

        # LLM via gateway (handles key loading + retry)
        self.gateway = gateway or LLMGateway()
        try:
            self.llm = self.gateway.get_llm() if self.gateway.has_api_key else None
        except Exception:
            self.llm = None

        try:
            mlflow.set_experiment("RAG_Inference_Monitoring")
        except Exception as e:
            logging.warning(f"Could not initialise MLflow experiment: {e}")

    @property
    def embedding_model(self):
        return get_embedding_model(self.embedding_model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @mlflow.trace(name="RAG_Prediction")
    def predict(self, query: str, chat_history: list = None, gateway: Optional[LLMGateway] = None) -> dict:
        """
        Run retrieval-augmented generation for *query*.

        Parameters
        ----------
        query        : The (already sanitised) user question.
        chat_history : Optional list[{"role": str, "content": str}] from
                       ConversationMemory or the request body. When provided
                       the query is first condensed into a standalone question.
        gateway      : Optional active LLMGateway instance (e.g. with custom API key).

        Returns
        -------
        {"answer": str, "sources": list[dict]}
        """
        try:
            logging.info(f"PredictionPipeline.predict called. Vector store: {self.persist_directory}")

            if not os.path.exists(self.persist_directory):
                return {
                    "answer": "The document index has not been created yet. Please upload a PDF first.",
                    "sources": [],
                }

            client = QdrantClient(path=self.persist_directory)
            try:
                if not client.collection_exists(self.collection_name):
                    return {
                        "answer": "The document index has not been created yet. Please upload a PDF first.",
                        "sources": [],
                    }

                count_res = client.count(collection_name=self.collection_name)
                if count_res.count == 0:
                    return {
                        "answer": "The document index is currently empty. Please upload and index a PDF document first.",
                        "sources": [],
                    }

                active_gw = gateway or self.gateway
                if not active_gw.has_api_key:
                    raise ValueError(
                        "No Groq API Key found. Please enter your Groq API key in the configuration bar to proceed."
                    )
                active_llm = active_gw.get_llm()

                start_time = time.time()
                # MLflow run (best-effort)
                active_run = None
                try:
                    if mlflow.active_run():
                        mlflow.end_run()
                    active_run = mlflow.start_run()
                    mlflow.log_param("query", query)
                    mlflow.log_param("embedding_model", self.embedding_model_name)
                    mlflow.log_param("vector_store", "Qdrant")
                except Exception as me:
                    logging.warning(f"Could not start MLflow run: {me}")
                    active_run = None

                try:
                    # 1. Condense question using chat history
                    standalone_query = self._condense_query(
                        query, chat_history or [], gateway=active_gw, llm=active_llm
                    )

                    # 2. Retrieval (Traced)
                    retrieval_start = time.time()
                    contexts, sources, avg_score = self._retrieve(client, standalone_query)
                    retrieval_duration = time.time() - retrieval_start

                    # 3. LLM generation (Traced)
                    llm_start = time.time()
                    answer = self._generate_answer(
                        contexts, standalone_query, chat_history, gateway=active_gw, llm=active_llm
                    )
                    llm_duration = time.time() - llm_start

                    total_duration = time.time() - start_time
                    estimated_tokens = (
                        len("\n\n".join(contexts)) + len(query) + len(answer)
                    ) // 4

                    # Log metrics to MLflow
                    if active_run:
                        try:
                            mlflow.log_metric("retrieval_time_sec", retrieval_duration)
                            mlflow.log_metric("llm_time_sec", llm_duration)
                            mlflow.log_metric("total_time_sec", total_duration)
                            mlflow.log_metric("mean_retrieval_score", avg_score)
                            mlflow.log_metric("answer_length", len(answer))
                            mlflow.log_metric("num_retrieved_docs", len(contexts))
                            mlflow.log_metric("estimated_tokens", estimated_tokens)
                        except Exception as e:
                            logging.warning(f"Failed to log MLflow metrics: {e}")

                    return {
                        "answer": answer,
                        "sources": sources,
                        "_meta": {
                            "latency_sec": round(total_duration, 3),
                            "num_docs": len(contexts),
                            "avg_score": round(avg_score, 4),
                            "estimated_tokens": estimated_tokens,
                        },
                    }
                finally:
                    if active_run and mlflow.active_run():
                        try:
                            mlflow.end_run()
                        except Exception as e:
                            logging.warning(f"Failed to end MLflow run: {e}")
            finally:
                client.close()

        except Exception as e:
            raise CustomException(e, sys)

    # ------------------------------------------------------------------
    # Traced Helpers
    # ------------------------------------------------------------------

    @mlflow.trace(name="Condense_Query")
    def _condense_query(
        self, query: str, chat_history: list, gateway: Optional[LLMGateway] = None, llm: Optional[Any] = None
    ) -> str:
        """Rewrite a follow-up question as a standalone question using history."""
        if not chat_history:
            return query
        gw = gateway or self.gateway
        model = llm or self.llm or gw.get_llm()
        try:
            condense_prompt = ChatPromptTemplate.from_template("""
Given the following conversation and a follow-up question, rephrase the follow-up question
to be a standalone question.

Chat History:
{history}

Follow Up Input: {question}

Standalone Question:""")
            history_str = "\n".join(
                f"{m['role']}: {m['content']}" for m in chat_history[-3:]
            )
            chain = condense_prompt | model
            result = gw.invoke_with_retry(
                chain, {"history": history_str, "question": query}
            )
            standalone = result.content.strip()
            logging.info(f"Condensed query: {standalone}")
            return standalone
        except Exception as e:
            err_str = str(e).lower()
            if "invalid groq api key" in err_str or "unauthorized" in err_str or "401" in err_str:
                raise
            logging.warning(f"Query condensation failed, using original: {e}")
            return query

    @mlflow.trace(name="Retrieval", attributes={"n_results": 8})
    def _retrieve(self, client: QdrantClient, query: str) -> tuple:
        """Retrieve matching documents from the Qdrant vector store."""
        try:
            count_res = client.count(collection_name=self.collection_name)
            if count_res.count == 0:
                return [], [], 0.0
        except Exception:
            return [], [], 0.0

        query_embedding = self.embedding_model.encode([query])[0]
        n_results = min(8, max(1, count_res.count))
        response = client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=n_results,
            with_payload=True,
        )

        if not response or not response.points:
            return [], [], 0.0

        filtered_contexts, sources = [], []
        all_contexts, all_sources = [], []
        for point in response.points:
            ctx = point.payload.get("page_content", "") if point.payload else ""
            meta = point.payload.get("metadata", {}) if point.payload else {}
            score = float(point.score) if point.score is not None else 0.0

            all_contexts.append(ctx)
            all_sources.append({"content": ctx, "metadata": meta, "score": score})
            if score > 0.05:
                filtered_contexts.append(ctx)
                sources.append({"content": ctx, "metadata": meta, "score": score})

        # Fallback: If strict threshold filtered out all chunks, take top candidates
        if not filtered_contexts and all_contexts:
            filtered_contexts = all_contexts[:4]
            sources = all_sources[:4]

        avg_score = (
            sum(s['score'] for s in sources) / len(sources) if sources else 0.0
        )
        return filtered_contexts, sources, avg_score

    @mlflow.trace(name="LLM_Generation")
    def _generate_answer(
        self, contexts: list, query: str, chat_history: list, gateway: Optional[LLMGateway] = None, llm: Optional[Any] = None
    ) -> str:
        """Generate response answer using LLM."""
        if not contexts:
            return (
                "I couldn't find any relevant information in the documents to answer your question. "
                "Could you please be more specific?"
            )

        context_text = "\n\n".join(contexts)
        history_text = (
            "\n".join(
                f"{m['role'].capitalize()}: {m['content']}"
                for m in (chat_history or [])[-5:]
            )
            if chat_history
            else ""
        )

        prompt = ChatPromptTemplate.from_template("""
You are "GroqRAG Turbo", an advanced AI specialised in analysing PDF documents.
The user has provided a document, and you have been given relevant snippets from it as "Context".

YOUR TASK:
1. Use the provided Context and Conversation History to answer the Question.
2. If the context contains a Table of Contents or index, use it to understand the structure,
   but look for the actual answer in the other snippets.
3. If the answer is absolutely not present in the context, politely state that the current
   document doesn't contain that information.
4. NEVER say you don't have access to the PDF — the Context below IS the PDF data.

Conversation History:
{history}

Context from PDF:
{context}

User Question: {question}

Direct Answer:""")

        gw = gateway or self.gateway
        model = llm or self.llm or gw.get_llm()
        chain = prompt | model
        response = gw.invoke_with_retry(
            chain,
            {"context": context_text, "question": query, "history": history_text},
        )
        return response.content
