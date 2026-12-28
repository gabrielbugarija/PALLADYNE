import math
import os

# Ollama Configuration
BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434/api"
)

MODEL = os.getenv(
    "OLLAMA_MODEL",
    "nemotron-3-nano:4b-q4_K_M"
)

# Context Management
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "4096"))

MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))

OVERHEAD_TOKENS = int(os.getenv("OVERHEAD_TOKENS", "96"))

MAX_LINK_TOKENS = int(os.getenv("MAX_LINK_TOKENS", "256"))

# Inference Configuration
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))


# Configuration Validation
if not 0 < MAX_OUTPUT_TOKENS < CONTEXT_WINDOW:
    raise ValueError("Invalid output token budget.")

if OVERHEAD_TOKENS < 0 or MAX_LINK_TOKENS < 0:
    raise ValueError("Token budgets cannot be negative.")

if not math.isfinite(REQUEST_TIMEOUT) or REQUEST_TIMEOUT <= 0:
    raise ValueError("Request timeout must be positive.")

if not 0 <= TEMPERATURE <= 2:
    raise ValueError("Temperature must be between 0 and 2.")
