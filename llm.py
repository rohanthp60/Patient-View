import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


_ENV_FILE = Path(__file__).with_name(".env")
_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
_DEFAULT_OLLAMA_URL = "http://localhost:11434"
_DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


def _dotenv_setting(name: str, default: str | None = None) -> str | None:
    try:
        lines = _ENV_FILE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return default

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, separator, value = line.partition("=")
        if separator and key.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            return value
    return default


def _setting(name: str, default: str | None = None) -> str | None:
    if name == "GROQ_API_KEY":
        return _dotenv_setting(name, default)

    value = os.environ.get(name)
    if value is not None:
        return value
    return _dotenv_setting(name, default)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={**headers, "User-Agent": "Patient-Views/1.0"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except HTTPError as error:
        detail = error.read(2048).decode("utf-8", errors="replace").strip()
        message = f"LLM request failed with HTTP {error.code}"
        if detail:
            message = f"{message}: {detail}"
        raise RuntimeError(message) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach LLM endpoint: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("LLM endpoint returned invalid JSON") from error

    if not isinstance(result, dict):
        raise RuntimeError("LLM endpoint returned an unexpected response")
    return result


def chat(
    prompt: str,
    system_prompt: str | None = None,
    timeout: float = 120,
    *,
    use_groq: bool = False,
) -> str:
    """Send a prompt to Groq when use_groq is true, otherwise to local Ollama."""
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    if use_groq:
        api_key = _setting("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY must be set when use_groq=True")
        model = _setting("GROQ_MODEL", _DEFAULT_GROQ_MODEL)
        result = _post_json(
            "https://api.groq.com/openai/v1/chat/completions",
            {"model": model, "messages": messages},
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout,
        )
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Groq returned an unexpected chat response") from error
    else:
        base_url = (_setting("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_URL) or "").rstrip("/")
        model = _setting("OLLAMA_MODEL", _DEFAULT_OLLAMA_MODEL)
        result = _post_json(
            f"{base_url}/api/chat",
            {"model": model, "messages": messages, "stream": False},
            {"Content-Type": "application/json"},
            timeout,
        )
        try:
            content = result["message"]["content"]
        except (KeyError, TypeError) as error:
            raise RuntimeError("Ollama returned an unexpected chat response") from error

    if not isinstance(content, str):
        raise RuntimeError("LLM returned a non-text response")
    return content
