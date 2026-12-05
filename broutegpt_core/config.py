import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


DEFAULT_CACHE_FILE = ".free_models_cache.json"

PROVIDER_RATE_INFO = {
    "ollama": ("Unlimited (Local)", "100% Free (Local)"),
    "gemini": ("~300-900 RPH (Flash)", "Free tier (Pro=0 quota)"),
    "groq": ("~1,800 RPH (30 RPM)", "Free tier (RPD capped)"),
    "openrouter": ("~1,200 RPH (50 RPD)", "100% Free (:free)"),
    "nvidia": ("~2,400 RPH (40 RPM)", "Free dev credits"),
    "huggingface": ("~100-300 RPH", "Free monthly quota"),
}


PROVIDER_SPECS = {
    "ollama": {
        "env_var": "OLLAMA_API_KEY",
        "display_name": "Ollama",
        "base_url_env": "OLLAMA_BASE_URL",
        "default_base_url": "http://localhost:11434",
        "key_prefixes": [],
        "local": True,
    },
    "gemini": {
        "env_var": "GEMINI_API_KEY",
        "display_name": "Google Gemini",
        "base_url_env": "GEMINI_BASE_URL",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "key_prefixes": ["AI"],
        "local": False,
    },
    "groq": {
        "env_var": "GROQ_API_KEY",
        "display_name": "Groq",
        "base_url_env": "GROQ_BASE_URL",
        "default_base_url": "https://api.groq.com/openai/v1",
        "key_prefixes": ["gsk_"],
        "local": False,
    },
    "openrouter": {
        "env_var": "OPENROUTER_API_KEY",
        "display_name": "OpenRouter",
        "base_url_env": "OPENROUTER_BASE_URL",
        "default_base_url": "https://openrouter.ai/api/v1",
        "key_prefixes": ["sk-or-"],
        "local": False,
    },
    "nvidia": {
        "env_var": "NVIDIA_API_KEY",
        "display_name": "NVIDIA",
        "base_url_env": "NVIDIA_BASE_URL",
        "default_base_url": "https://integrate.api.nvidia.com/v1",
        "key_prefixes": ["nvapi-"],
        "local": False,
    },
    "huggingface": {
        "env_var": "HF_API_KEY",
        "display_name": "Hugging Face",
        "base_url_env": "HF_BASE_URL",
        "default_base_url": "https://router.huggingface.co/v1",
        "key_prefixes": ["hf_"],
        "local": False,
    },
}


def get_provider_spec(provider: str) -> Optional[Dict]:
    """Return the PROVIDER_SPECS entry for a provider, or None if unknown."""
    return PROVIDER_SPECS.get(provider.lower())


def _redact_secrets(text: object) -> str:
    if text is None:
        return ""
    s = str(text)
    # 1. URL query params: key, api_key, apikey, token, secret, password, etc.
    s = re.sub(
        r"([?&](?:key|api_key|apikey|token|secret|password|auth|access_token|refresh_token)=)[^&\s'\"]+",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    # 2. Bearer tokens (with space or colon/space or newline/quotes/punctuation after bearer)
    s = re.sub(
        r"(bearer\s+)([a-zA-Z0-9_\-\.\~\\+\/]+=*)",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(bearer\s*:\s*)([a-zA-Z0-9_\-\.\~\\+\/]+=*)",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"bearer\s+[a-zA-Z0-9_\-\.~\\+/\:]+",
        "Bearer REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    # 3. x-api-key or Authorization headers or general key headers
    s = re.sub(
        r"(x-api-key\s*[:=]\s*)[a-zA-Z0-9_\-\.]+",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(['\"]?x-api-key['\"]?\s*[:=]\s*['\"])[^'\"]+(['\"])",
        r"\1REDACTED\2",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(['\"]?x-api-key['\"]?\s*[:=]\s*)([a-zA-Z0-9_\-\.]+)",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(api[-_]?key\s*[:=]\s*)[a-zA-Z0-9_\-\.]+",
        r"\1REDACTED",
        s,
        flags=re.IGNORECASE,
    )
    # 4. Raw provider key prefixes (AIza..., gsk_..., sk-or-v1-..., sk-ant-..., sk-..., nvapi-..., hf_...)
    # Reduced length floors to 8-10 chars to capture shorter test/dummy tokens while preventing false positives.
    s = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "AIzaREDACTED", s)
    s = re.sub(r"gsk_[0-9A-Za-z\-_]{8,}", "gsk_REDACTED", s)
    s = re.sub(r"sk-or-(?:v1-)?[0-9A-Za-z\-_]{8,}", "sk-or-REDACTED", s)
    s = re.sub(r"sk-(?:ant|proj|live|test)-[0-9A-Za-z\-_]{8,}", "sk-REDACTED", s)
    s = re.sub(r"\bsk-[0-9A-Za-z\-_]{8,}", "sk-REDACTED", s)
    s = re.sub(r"nvapi-[0-9A-Za-z\-_]{10,}", "nvapi-REDACTED", s)
    s = re.sub(r"hf_[0-9A-Za-z\-_]{8,}", "hf_REDACTED", s)
    return s


def _is_secret_header_key(key: str) -> bool:
    """Check if a dict key indicates a secret-bearing header or field."""
    key_lower = key.lower()
    secret_patterns = [
        "x-api-key", "authorization", "api-key", "apikey", "api_key",
        "secret", "token", "password", "auth", "access_token",
        "refresh_token", "private_key", "client_secret",
    ]
    return any(pattern in key_lower for pattern in secret_patterns)


def redact_dict(obj: object) -> object:
    """Recursively traverse dictionaries, lists, and tuples to redact secrets in all string values or secret keys."""
    if isinstance(obj, str):
        return _redact_secrets(obj)
    elif isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if isinstance(k, str) and _is_secret_header_key(k):
                if isinstance(v, str) and "bearer" in v.lower():
                    # Preserve Bearer prefix if present
                    parts = v.split(maxsplit=1)
                    if len(parts) > 1 and parts[0].lower() == "bearer":
                        result[k] = f"{parts[0]} REDACTED"
                    else:
                        result[k] = "Bearer REDACTED"
                else:
                    result[k] = "REDACTED"
            else:
                result[k] = redact_dict(v)
        return result
    elif isinstance(obj, list):
        return [redact_dict(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(redact_dict(item) for item in obj)
    return obj


def _load_env_file(env_path: str = ".env") -> None:
    load_layered_env(env_path=env_path)


def load_layered_env(env_path: Optional[str] = None) -> None:
    """Resolve and load environment variables in layered precedence order:
    1. Explicit env_path (if provided and exists)
    2. Project-level .env (in current working directory)
    3. User-level ~/.broutegpt/.env (if exists)

    Does not override pre-existing os.environ variables.
    """
    paths_to_check = []
    if env_path:
        paths_to_check.append(Path(env_path))
    
    # Project-level .env
    proj_env = Path(".env")
    if proj_env not in paths_to_check:
        paths_to_check.append(proj_env)
        
    # User-level ~/.broutegpt/.env
    user_env = Path.home() / ".broutegpt" / ".env"
    if user_env not in paths_to_check:
        paths_to_check.append(user_env)

    for path in paths_to_check:
        if not path.exists():
            continue
        if load_dotenv is not None:
            # python-dotenv load_dotenv(..., override=False)
            load_dotenv(dotenv_path=str(path), override=False)
        else:
            try:
                for raw_line in path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key, value = key.strip(), value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
            except Exception:
                pass


def _is_valid_key(val: Optional[str]) -> bool:
    """Check if a value looks like a valid API key (not empty, not placeholder, not whitespace-only)."""
    if not val:
        return False
    stripped = val.strip()
    if not stripped:
        return False
    # Reject common placeholder patterns
    lower = stripped.lower()
    if lower.startswith("your_") or lower in ("changeme", "replace_me", "xxx", "your_api_key", "your_key"):
        return False
    # Reject keys that are only whitespace or obvious placeholders
    if re.fullmatch(r"\s*", stripped):
        return False
    return True


def validate_provider_key(provider: str, value: Optional[str]) -> bool:
    """Validate an API key for a specific provider.

    Rejects empty strings, placeholder tokens (your_*, changeme, replace_me, xxx),
    and whitespace-corrupted keys. Also checks provider-specific key prefixes
    when defined in PROVIDER_SPECS.
    """
    if not _is_valid_key(value):
        return False
    spec = get_provider_spec(provider)
    if spec is None:
        return False
    prefixes = spec.get("key_prefixes", [])
    if prefixes:
        stripped = value.strip()
        return any(stripped.startswith(prefix) for prefix in prefixes)
    return True


def get_or_prompt_api_key(key_name: str, display_name: str, required: bool = False) -> Optional[str]:
    api_key = os.environ.get(key_name)
    if api_key and _is_valid_key(api_key):
        return api_key.strip()
    if not required:
        return None
    if not sys.stdin.isatty():
        print(f"Error: {display_name} not found in environment and running non-interactively.")
        sys.exit(1)
    print(f"Warning: {display_name} not found in .env.")
    user_input = input(f"Please enter your {display_name}: ").strip()
    if not user_input:
        sys.exit(f"Error: {display_name} cannot be empty.")
    return user_input


def load_all_api_keys(env_path: str = ".env") -> Dict[str, str]:
    _load_env_file(env_path)
    loaded = {}
    for key_name, label in [
        ("GEMINI_API_KEY", "Gemini API Key"),
        ("GROQ_API_KEY", "Groq API Key"),
        ("OPENROUTER_API_KEY", "OpenRouter API Key"),
        ("NVIDIA_API_KEY", "NVIDIA API Key"),
        ("HF_API_KEY", "Hugging Face API Key"),
    ]:
        val = get_or_prompt_api_key(key_name, label, required=False)
        if val:
            loaded[key_name] = val
    return loaded


@dataclass
class BroutegptRuntimeConfig:
    local_models_enabled: bool = False
    max_cooldown_seconds: float = 20.0
    ollama_base_url: str = "http://localhost:11434"
    cache_file: str = DEFAULT_CACHE_FILE


def load_runtime_config(local_models_enabled: Optional[bool] = None) -> BroutegptRuntimeConfig:
    env_local = os.environ.get("BROUTEGPT_LOCAL_MODELS", "0") == "1"
    if local_models_enabled is not None:
        resolved_local = local_models_enabled
    else:
        resolved_local = env_local
    ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    cache_file = os.environ.get("BROUTEGPT_CACHE_FILE", DEFAULT_CACHE_FILE)
    return BroutegptRuntimeConfig(
        local_models_enabled=resolved_local,
        max_cooldown_seconds=20.0,
        ollama_base_url=ollama_base_url,
        cache_file=cache_file,
    )


def get_config_diagnostics(env_path: str = ".env") -> Dict:
    """Return redacted configuration diagnostics including providers, masked key previews,
    local_models_enabled status, and cache file metadata without leaking secrets.
    """
    _load_env_file(env_path)
    runtime = load_runtime_config()

    providers = []
    for prov_name, spec in PROVIDER_SPECS.items():
        env_var = spec.get("env_var")
        val = os.environ.get(env_var, "") if env_var else ""
        configured = _is_valid_key(val)
        
        key_preview = "Not Configured"
        if val and len(val.strip()) > 0:
            stripped = val.strip()
            if len(stripped) <= 8:
                key_preview = "REDACTED"
            else:
                key_preview = f"{stripped[:4]}...{stripped[-4:]} (REDACTED)"
        elif configured:
            key_preview = "Configured (Masked)"

        providers.append({
            "name": prov_name,
            "display_name": spec.get("display_name", prov_name),
            "env_var": env_var,
            "configured": configured,
            "key_preview": _redact_secrets(key_preview),
            "local": spec.get("local", False),
        })

    cache_path = Path(runtime.cache_file)
    cache_exists = cache_path.exists()
    cache_size = cache_path.stat().st_size if cache_exists else 0

    return {
        "providers": providers,
        "local_models_enabled": runtime.local_models_enabled,
        "max_cooldown_seconds": runtime.max_cooldown_seconds,
        "ollama_base_url": runtime.ollama_base_url,
        "cache_file": runtime.cache_file,
        "cache_file_exists": cache_exists,
        "cache_file_size": cache_size,
    }
