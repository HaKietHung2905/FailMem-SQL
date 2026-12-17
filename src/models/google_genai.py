"""
Google Generative AI Model Wrapper
Supports:
  - Google AI Studio (API key)
  - Vertex AI Gemini (ADC)
  - Vertex AI MaaS / Llama / DeepSeek (requests-based, no openai pkg needed)
"""

import re
import time
import os
import subprocess
from typing import Optional, List
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from google.api_core import exceptions as google_exceptions
from utils.logging_utils import get_logger

logger = get_logger(__name__)
load_dotenv()


class LLMUsageTracker:
    """
    Process-wide counter of LLM usage, so runs can report cost/latency per
    query (reviewers: "five LLM calls per question plus distillation calls;
    please report tokens or latency relative to the baselines").

    calls            : logical generate() calls (one per candidate / attempt)
    http_requests    : HTTP requests incl. retries after 429 / timeouts
    prompt_tokens    : as reported by the API (0 if the backend omits usage)
    completion_tokens: idem
    latency_s        : wall-clock time inside generate(), incl. retry waits
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = 0
        self.http_requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency_s = 0.0
        self.errors = 0

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "http_requests": self.http_requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": round(self.latency_s, 4),
            "errors": self.errors,
        }

    @staticmethod
    def delta(after: dict, before: dict) -> dict:
        return {k: (round(after[k] - before[k], 4) if isinstance(after[k], float)
                    else after[k] - before[k]) for k in after}

    def add_tokens(self, prompt_tokens, completion_tokens):
        try:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
        except (TypeError, ValueError):
            pass


LLM_USAGE = LLMUsageTracker()


def _record_gemini_usage(response):
    meta = getattr(response, "usage_metadata", None)
    if meta is not None:
        LLM_USAGE.add_tokens(getattr(meta, "prompt_token_count", 0),
                             getattr(meta, "candidates_token_count", 0))


class GoogleGenAI:
    """Wrapper for Google's Generative AI models (Gemini + MaaS)"""

    def __init__(
        self,
        model_name: str = "meta/llama-4-maverick-17b-128e-instruct-maas",
        api_key: Optional[str] = None,
        use_vertex_ai: bool = False,
        project_id: Optional[str] = None,
        location: str = "us-east5"
    ):
        self.model_name = model_name
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = location
        self.use_vertex_ai = use_vertex_ai or os.getenv("USE_VERTEX_AI", "").lower() == "true"

        if self._is_maas_model(model_name):
            self._init_maas()
        elif self.use_vertex_ai:
            self._init_vertex_ai(project_id, location)
        else:
            self._init_ai_studio(api_key)

    def _is_maas_model(self, model_name: str) -> bool:
        maas_prefixes = ("deepseek-ai/", "meta/", "mistral-ai/", "anthropic/")
        return any(model_name.startswith(p) for p in maas_prefixes)

    # ------------------------------------------------------------------ #
    #  MaaS backend — pure requests, no openai package needed             #
    # ------------------------------------------------------------------ #
    def _init_maas(self):
        import requests
        self.backend = "Vertex AI MaaS"
        self._requests = requests
        if not self.project_id:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is not set")
        self._maas_url = (
            f"https://{self.location}-aiplatform.googleapis.com/v1/"
            f"projects/{self.project_id}/locations/{self.location}"
            f"/endpoints/openapi/chat/completions"
        )
        self._token = self._get_access_token()
        self._token_expiry = time.time() + 3500
        logger.info(f"Initialized Vertex AI MaaS: model={self.model_name}, project={self.project_id}, location={self.location}")

    def _get_access_token(self) -> str:
        """Get access token — tries gcloud print-access-token first, falls back to google-auth"""
        # 1. gcloud print-access-token (matches what works in curl)
        try:
            result = subprocess.run(
                ["gcloud", "auth", "print-access-token"],
                capture_output=True, text=True, check=True
            )
            token = result.stdout.strip()
            if token:
                logger.debug("Access token obtained via gcloud auth print-access-token")
                return token
        except Exception as e:
            logger.debug(f"gcloud print-access-token failed: {e}")

        # 2. application-default fallback
        try:
            result = subprocess.run(
                ["gcloud", "auth", "application-default", "print-access-token"],
                capture_output=True, text=True, check=True
            )
            token = result.stdout.strip()
            if token:
                logger.debug("Access token obtained via application-default")
                return token
        except Exception as e:
            logger.debug(f"gcloud application-default failed: {e}")

        # 3. google-auth library last resort
        try:
            import google.auth
            import google.auth.transport.requests
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            creds.refresh(google.auth.transport.requests.Request())
            if creds.token:
                logger.debug("Access token obtained via google-auth library")
                return creds.token
        except Exception as e:
            logger.debug(f"google-auth library failed: {e}")

        raise RuntimeError(
            "Could not obtain GCP access token. "
            "Run: gcloud auth login && gcloud auth application-default login"
        )

    def _refresh_token_if_needed(self):
        if time.time() > self._token_expiry:
            self._token = self._get_access_token()
            # gcloud returns its CACHED token, which may expire in a few minutes:
            # re-fetch every 10 min instead of assuming a fresh 1-hour token.
            self._token_expiry = time.time() + 600
            logger.info("Refreshed MaaS access token")

    def _wrap_prompt_for_maas(
        self,
        prompt: str,
        prefill: Optional[str] = "SELECT ",
        system: Optional[str] = None,
    ) -> list:
        """Wrap prompt as chat messages. prefill seeds the assistant turn.

        system: overrides the SQL-only system prompt (used by the ReasoningBank
        LLM memory distiller, which must answer in JSON, not SQL).
        prefill=None or "": no assistant turn is added.
        """
        if system is not None:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": prompt}]
            if prefill:
                messages.append({"role": "assistant", "content": prefill})
            return messages
        system = (
            "You are a SQL query generator. You output ONLY SQL.\n"
            "ABSOLUTE RULES — no exceptions:\n"
            "1. Output a single SQL query and nothing else\n"
            "2. No explanations, no reasoning, no comments\n"
            "3. No markdown, no code fences, no backticks\n"
            "4. No 'But', 'However', 'Note', or any English text whatsoever\n"
            "5. If unsure, output your best-guess SQL — never output plain text\n"
            "6. ALWAYS output a complete query: SELECT ... FROM ...\n"
            "7. Stop immediately after the last SQL token\n"
            "Your entire response must be valid SQL starting with SELECT."
        )
        messages = [
            {"role": "system",    "content": system},
            {"role": "user",      "content": prompt},
        ]
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        return messages

    def _generate_maas(
        self,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        prefill: Optional[str] = "SELECT ",
        system: Optional[str] = None,
    ) -> str:
        self._refresh_token_if_needed()
        import requests as _req
 
        MAX_RETRIES = 5
        BASE_WAIT   = 30
        MAX_WAIT    = 120
 
        messages = self._wrap_prompt_for_maas(prompt, prefill=prefill, system=system)
 
        has_prefill     = messages and messages[-1].get("role") == "assistant"
        prefill_content = messages[-1].get("content", "") if has_prefill else ""
 
        payload = {
            "model":       self.model_name,
            "messages":    messages,
            "temperature": temperature,
            "max_tokens":  max_output_tokens,
        }
        last_exc = None
        for attempt in range(MAX_RETRIES):
            try:
                if attempt > 0:
                    self._refresh_token_if_needed()
 
                headers = {
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type":  "application/json",
                }
                LLM_USAGE.http_requests += 1
                resp = self._requests.post(
                    self._maas_url, headers=headers, json=payload, timeout=120
                )
 
                if resp.status_code == 401 and attempt < MAX_RETRIES - 1:
                    logger.warning("MaaS 401 Unauthorized — refreshing access token and retrying")
                    self._token_expiry = 0
                    continue

                if resp.status_code == 429:
                    wait = min(BASE_WAIT * (2 ** attempt), MAX_WAIT)
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait = max(wait, int(retry_after))
                        except ValueError:
                            pass
                    if attempt < MAX_RETRIES - 1:
                        logger.warning(
                            f"MaaS 429 rate-limited (attempt {attempt + 1}/{MAX_RETRIES}). "
                            f"Waiting {wait}s before retry…"
                        )
                        time.sleep(wait)
                        continue
                    else:
                        resp.raise_for_status()
 
                resp.raise_for_status()
 
                body = resp.json()
                usage = body.get("usage") or {}
                LLM_USAGE.add_tokens(usage.get("prompt_tokens"), usage.get("completion_tokens"))
                content = body["choices"][0]["message"]["content"] or ""
                content = re.sub(r"<think>.*?</think>", "", content,
                                 flags=re.DOTALL).strip()
 
                if has_prefill and prefill_content \
                        and not content.upper().startswith("SELECT"):
                    content = prefill_content + " " + content
 
                return content
 
            except _req.exceptions.HTTPError as e:
                last_exc = e
                if "429" in str(e) and attempt < MAX_RETRIES - 1:
                    wait = min(BASE_WAIT * (2 ** attempt), MAX_WAIT)
                    logger.warning(
                        f"MaaS HTTPError 429 (attempt {attempt + 1}/{MAX_RETRIES}). "
                        f"Waiting {wait}s…"
                    )
                    time.sleep(wait)
                else:
                    raise
 
            except _req.exceptions.Timeout:
                last_exc = Exception("Request timed out")
                wait = min(BASE_WAIT * (2 ** attempt), MAX_WAIT)
                logger.warning(
                    f"MaaS timeout (attempt {attempt + 1}). Retrying in {wait}s…"
                )
                if attempt < MAX_RETRIES - 1:
                    time.sleep(wait)
                else:
                    raise
 
        raise last_exc or RuntimeError("MaaS request failed after max retries")
    
    # ------------------------------------------------------------------ #
    #  Google AI Studio backend                                           #
    # ------------------------------------------------------------------ #
    def _init_ai_studio(self, api_key: Optional[str]):
        try:
            import google.generativeai as genai
            self.genai = genai
            self.backend = "AI Studio"
            self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not self.api_key:
                logger.warning("GEMINI_API_KEY not found.")
            else:
                genai.configure(api_key=self.api_key)
            if not self.model_name.startswith("models/"):
                self.model_name = f"models/{self.model_name}"
            self.model = genai.GenerativeModel(self.model_name)
            logger.info(f"Initialized Google AI Studio: {self.model_name}")
        except ImportError:
            raise RuntimeError("google-generativeai not installed.")

    def _generate_ai_studio(self, prompt, temperature, max_output_tokens, stop_sequences):
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        gen_cfg = self.genai.types.GenerationConfig(
            candidate_count=1, max_output_tokens=max_output_tokens,
            temperature=temperature, stop_sequences=stop_sequences
        )
        safety = [
            {"category": "HARM_CATEGORY_HARASSMENT",        "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH",       "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        try:
            LLM_USAGE.http_requests += 1
            r = self.model.generate_content(prompt, generation_config=gen_cfg, safety_settings=safety)
            _record_gemini_usage(r)
            return r.text
        except Exception as e:
            if "429" in str(e):
                logger.warning("Rate limit hit, waiting 60s...")
                time.sleep(60)
                LLM_USAGE.http_requests += 1
                r = self.model.generate_content(prompt, generation_config=gen_cfg)
                _record_gemini_usage(r)
                return r.text
            raise

    # ------------------------------------------------------------------ #
    #  Vertex AI Gemini backend                                           #
    # ------------------------------------------------------------------ #
    def _init_vertex_ai(self, project_id: Optional[str], location: str):
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel
            self.backend = "Vertex AI Gemini"
            self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
            self.location = location
            if self.model_name.startswith("models/"):
                self.model_name = self.model_name.replace("models/", "")
            vertexai.init(project=self.project_id, location=self.location)
            self.model = GenerativeModel(self.model_name)
            logger.info(f"Initialized Vertex AI Gemini: {self.model_name}")
        except ImportError:
            raise RuntimeError("google-cloud-aiplatform not installed.")

    @retry(
        retry=retry_if_exception_type(google_exceptions.ResourceExhausted),
        wait=wait_exponential(multiplier=2, min=30, max=180),
        stop=stop_after_attempt(6)
    )
    def _generate_vertex_ai(self, prompt, temperature, max_output_tokens, stop_sequences):
        from vertexai.generative_models import GenerationConfig, SafetySetting, HarmCategory, HarmBlockThreshold
        gen_cfg = GenerationConfig(
            temperature=temperature, max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences or []
        )
        safety = [
            SafetySetting(category=HarmCategory.HARM_CATEGORY_HARASSMENT,        threshold=HarmBlockThreshold.BLOCK_NONE),
            SafetySetting(category=HarmCategory.HARM_CATEGORY_HATE_SPEECH,       threshold=HarmBlockThreshold.BLOCK_NONE),
            SafetySetting(category=HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold=HarmBlockThreshold.BLOCK_NONE),
            SafetySetting(category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=HarmBlockThreshold.BLOCK_NONE),
        ]
        try:
            LLM_USAGE.http_requests += 1
            r = self.model.generate_content(prompt, generation_config=gen_cfg, safety_settings=safety)
            _record_gemini_usage(r)
            return r.text
        except google_exceptions.ResourceExhausted as e:
            logger.warning(f"Vertex AI 429 - will retry: {e}")
            raise
        except Exception as e:
            logger.error(f"Vertex AI generation error: {e}")
            raise

    # ------------------------------------------------------------------ #
    #  Unified entry point                                                #
    # ------------------------------------------------------------------ #
    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        stop_sequences=None,
        prefill: Optional[str] = "SELECT ",
        system: Optional[str] = None,
    ) -> str:
        """
        Generate text from a prompt.
 
        prefill: assistant turn prefix injected into the chat messages.
                 Default "SELECT " forces SQL output.
                 Pass a longer string on retry to force specific SQL structure,
                 e.g. "SELECT name FROM " to prevent truncation before FROM.
                 None/"" = no prefill (free-text answers, e.g. JSON).
        system:  replaces the SQL-only system prompt (MaaS). For the other
                 backends it is prepended to the prompt.
        """
        LLM_USAGE.calls += 1
        start = time.time()
        try:
            if self._is_maas_model(self.model_name):
                return self._generate_maas(prompt, temperature, max_output_tokens,
                                           prefill=prefill, system=system)
            if system:
                prompt = f"{system}\n\n{prompt}"
            if self.use_vertex_ai:
                return self._generate_vertex_ai(prompt, temperature,
                                                max_output_tokens, stop_sequences)
            return self._generate_ai_studio(prompt, temperature,
                                            max_output_tokens, stop_sequences)
        except Exception:
            LLM_USAGE.errors += 1
            raise
        finally:
            LLM_USAGE.latency_s += time.time() - start