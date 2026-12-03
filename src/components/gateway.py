"""
gateway.py — LLM API Gateway Component

Single, authoritative place to create and configure the Groq LLM.
Provides retry logic with exponential back-off for transient API errors.
"""
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from src.exception import CustomException
from src.logger import logging

load_dotenv()


@dataclass
class GatewayConfig:
    model_name: str = ""           # Falls back to GROQ_MODEL_NAME env var
    temperature: float = 0.2
    max_retries: int = 3
    retry_base_delay: float = 1.0  # seconds; doubles on each retry
    request_timeout: int = 60      # seconds


class LLMGateway:
    """
    Centralised factory and invocation wrapper for the Groq LLM.

    Usage
    -----
    gateway = LLMGateway()
    llm     = gateway.get_llm()
    result  = gateway.invoke_with_retry(chain, {"query": "..."})
    """

    def __init__(self, config: Optional[GatewayConfig] = None, api_key: Optional[str] = None):
        self.config = config or GatewayConfig()
        self._llm: Optional[ChatGroq] = None
        self._custom_api_key = api_key.strip() if api_key else ""
        self._load_api_key()
        logging.info(f"LLMGateway initialised (model={self._model_name()}).")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def has_api_key(self) -> bool:
        """Check if an API key is available."""
        return bool(self._api_key and len(self._api_key.strip()) > 0)

    @staticmethod
    def validate_api_key(key: str) -> tuple[bool, str]:
        """
        Validate whether the given API key is authentic and active by doing
        a lightweight test call via the Groq client (which is the currently
        configured provider). Returns (is_valid: bool, message: str).
        """
        clean_key = (key or "").strip().strip('"').strip("'")
        if not clean_key:
            return False, "API key cannot be empty. Please enter a valid API key."

        try:
            import groq
            client = groq.Groq(api_key=clean_key, timeout=10.0)
            # Fast test call: list available models
            client.models.list()
            return True, "API key is valid and active!"
        except Exception as e:
            err_msg = str(e)
            err_lower = err_msg.lower()
            if "401" in err_msg or "invalid_api_key" in err_lower or "authentication" in err_lower:
                return False, "Invalid API Key: The provided key was rejected (401 Unauthorized). Please check and try again."
            elif "rate_limit" in err_lower or "429" in err_msg:
                return False, "Rate limit reached or quota exceeded on this API Key."
            else:
                return False, f"API Key verification failed: {err_msg}"

    def get_llm(self) -> ChatGroq:
        """Return a configured ChatGroq instance (singleton per gateway)."""
        if self._llm is None:
            self._llm = self._build_llm()
        return self._llm

    def invoke_with_retry(self, chain: Any, inputs: dict) -> Any:
        """
        Invoke a LangChain chain with exponential back-off retry.
        Fails fast without retrying on authentication/authorization errors.

        Parameters
        ----------
        chain  : Any runnable LangChain chain
        inputs : dict of chain input variables

        Returns
        -------
        Chain output on success.

        Raises
        ------
        ValueError on missing or invalid API keys.
        CustomException after max_retries exhausted for transient errors.
        """
        if not self.has_api_key:
            raise ValueError(
                "No API Key found. Please enter your LLM API key in the configuration bar to proceed."
            )

        delay = self.config.retry_base_delay
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.config.max_retries + 1):
            try:
                return chain.invoke(inputs)
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()

                # Fail fast on authentication/credential errors (retrying will not fix an invalid key)
                if "401" in err_str or "invalid_api_key" in err_str or "authenticationerror" in err_str or "invalid api key" in err_str:
                    logging.error(f"Authentication error during LLM invocation: {exc}")
                    raise ValueError(
                        "Invalid API Key: The key was rejected (401 Unauthorized). "
                        "Please verify or update your API key in the settings above."
                    ) from exc

                if attempt < self.config.max_retries:
                    logging.warning(
                        f"LLM invoke attempt {attempt}/{self.config.max_retries} failed: {exc}. "
                        f"Retrying in {delay:.1f}s…"
                    )
                    time.sleep(delay)
                    delay *= 2  # exponential back-off
                else:
                    logging.error(f"All {self.config.max_retries} LLM invoke attempts failed.")

        raise CustomException(last_exc, sys)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_api_key(self) -> None:
        if self._custom_api_key:
            self._api_key = self._custom_api_key
            logging.info(f"Custom user GROQ_API_KEY provided (starts: {self._api_key[:4]}… ends: {self._api_key[-4:]})")
            return

        raw = os.getenv("GROQ_API_KEY", "")
        api_key = raw.strip().strip('"').strip("'")
        if not api_key:
            logging.warning("GROQ_API_KEY not found in environment variables.")
        else:
            logging.info(f"GROQ_API_KEY loaded from environment (starts: {api_key[:4]}… ends: {api_key[-4:]})")
        self._api_key = api_key

    def _model_name(self) -> str:
        return self.config.model_name or os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b")

    def _build_llm(self) -> ChatGroq:
        if not self._api_key:
            raise ValueError(
                "API Key is missing. Please provide a valid API key in the configuration bar."
            )
        try:
            return ChatGroq(
                api_key=self._api_key,
                groq_api_key=self._api_key,
                model_name=self._model_name(),
                temperature=self.config.temperature,
            )
        except Exception as e:
            raise CustomException(e, sys)
