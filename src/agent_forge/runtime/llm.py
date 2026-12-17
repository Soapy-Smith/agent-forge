"""Layer 1: model-agnostic LLM adapter.

`LLMClient` routes a *role* (orchestrator / worker / verifier / custom) to a concrete
model from `models.yaml`, and wraps one raw provider call with everything the rest of
the runtime relies on:

* structured output (pydantic model or raw JSON Schema) with native `response_format`
  where the model supports it, prompt-injected schema otherwise, tolerant JSON
  extraction, validation, and bounded repair re-prompts;
* transient-error retry (exponential backoff + jitter), then model fallbacks;
* run-wide budget enforcement and `llm.call` trace events.

The module imports only core dependencies. `litellm` is imported lazily by
`LiteLLMProvider`, so `MockProvider` (and any custom `Provider`) works without it.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from agent_forge.runtime.types import Budget, BudgetExceeded, LLMResponse, Message, NullTracer, Tracer, Usage

__all__ = [
    "DefaultsConfig",
    "LLMClient",
    "LLMError",
    "LiteLLMProvider",
    "MockProvider",
    "ModelsConfig",
    "ModelsConfigError",
    "ProfileConfig",
    "Provider",
    "ProviderResult",
    "RoleConfig",
    "StructuredOutputError",
    "TransientLLMError",
    "extract_json",
    "load_models_config",
    "stub_from_schema",
]

ENV_MODELS_PATH = "AGENT_FORGE_MODELS"
ENV_PROFILE = "AGENT_FORGE_PROFILE"
ENV_MODEL_PREFIX = "AGENT_FORGE_MODEL_"
MOCK_PREFIX = "mock/"
PACKAGED_DEFAULT = Path(__file__).resolve().parent.parent / "models.default.yaml"
FALLBACK_ROLE = "worker"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class LLMError(RuntimeError):
    """A provider call failed in a way that retrying will not fix (or retries ran out)."""


class TransientLLMError(LLMError):
    """A retryable failure: rate limit, timeout, connection problem, 5xx."""


class StructuredOutputError(LLMError):
    """The model never produced JSON matching the schema within the repair budget."""

    def __init__(self, message: str, *, last_text: str = "", error: str = "", attempts: int = 0,
                 usage: Usage | None = None):
        super().__init__(message)
        self.last_text = last_text
        self.error = error
        self.attempts = attempts
        self.usage = usage or Usage()


class ModelsConfigError(ValueError):
    """models.yaml is missing, malformed, or does not define the requested profile/role."""


# --------------------------------------------------------------------------- #
# models.yaml
# --------------------------------------------------------------------------- #


class RoleConfig(BaseModel):
    """One role -> model binding."""

    model_config = ConfigDict(extra="forbid")

    model: str
    temperature: float | None = 0.2  # null = do not send (some reasoning models reject it)
    max_tokens: int | None = 4096
    api_base: str | None = None
    api_key_env: str | None = None  # NAME of the env var holding the key; never the key itself

    @field_validator("api_key_env")
    @classmethod
    def _api_key_env_is_a_name(cls, v: str | None) -> str | None:
        # A pasted key must not end up in listings or error messages: reject it without echoing it.
        if v is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v):
            raise PydanticCustomError(
                "api_key_env_name",
                "api_key_env must be the NAME of an environment variable (letters, digits, underscore), "
                "not the key itself; the value given is not shown",
            )
        return v
    fallbacks: list[str | dict[str, Any]] = Field(default_factory=list)  # model strings or partial role dicts
    extra: dict[str, Any] = Field(default_factory=dict)  # passed through to the provider call
    cost_per_1k_input: float | None = None  # USD; overrides the provider-reported cost
    cost_per_1k_output: float | None = None
    native_json_schema: bool | None = None  # None = ask the provider; True/False = force
    timeout_s: float | None = None  # overrides defaults.timeout_s


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = ""
    roles: dict[str, RoleConfig] = Field(default_factory=dict)


class DefaultsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    json_repair_retries: int = Field(default=2, ge=0)
    transient_retries: int = Field(default=3, ge=0)
    timeout_s: float = Field(default=120.0, gt=0)
    backoff_base_s: float = Field(default=1.0, ge=0)
    backoff_max_s: float = Field(default=30.0, ge=0)


class ModelsConfig(BaseModel):
    """Parsed models.yaml."""

    model_config = ConfigDict(extra="forbid")

    default_profile: str = "mock"
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)
    source_path: str | None = Field(default=None, exclude=True)

    def active_profile_name(self, profile: str | None = None) -> str:
        """Explicit argument > $AGENT_FORGE_PROFILE > default_profile."""
        name = profile or os.environ.get(ENV_PROFILE) or self.default_profile
        if name not in self.profiles:
            known = ", ".join(sorted(self.profiles)) or "(none)"
            raise ModelsConfigError(f"unknown model profile {name!r}; available profiles: {known}")
        return name

    def resolve_role(self, role: str, profile: str | None = None) -> tuple[str, RoleConfig]:
        """Return `(resolved_role_name, RoleConfig)`.

        An unknown role falls back to `worker` (then to the profile's first role).
        `$AGENT_FORGE_MODEL_<ROLE>` overrides the model for the *requested* role name.
        """
        pname = self.active_profile_name(profile)
        roles = self.profiles[pname].roles
        if not roles:
            raise ModelsConfigError(f"profile {pname!r} defines no roles")
        resolved = role if role in roles else (FALLBACK_ROLE if FALLBACK_ROLE in roles else next(iter(roles)))
        cfg = roles[resolved]
        override = None
        for key in dict.fromkeys((role, resolved)):
            override = os.environ.get(ENV_MODEL_PREFIX + re.sub(r"[^A-Za-z0-9]", "_", key).upper())
            if override:
                break
        if override and override != cfg.model:
            update: dict[str, Any] = {"model": override}
            if _vendor(override) != _vendor(cfg.model):
                # endpoint, key and price belong to the old vendor; let the provider use its defaults
                update.update(api_base=None, api_key_env=None, cost_per_1k_input=None,
                              cost_per_1k_output=None, native_json_schema=None)
            cfg = cfg.model_copy(update=update)
        return resolved, cfg


def _vendor(model: str) -> str:
    return model.split("/", 1)[0] if "/" in model else ""


def load_models_config(path: Path | None = None) -> ModelsConfig:
    """Load models.yaml. Search order: explicit path, $AGENT_FORGE_MODELS, ./models.yaml, packaged default."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    elif os.environ.get(ENV_MODELS_PATH):
        candidates.append(Path(os.environ[ENV_MODELS_PATH]))
    else:
        candidates += [Path.cwd() / "models.yaml", PACKAGED_DEFAULT]
    for cand in candidates:
        if cand.is_file():
            try:
                raw = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                raise ModelsConfigError(f"{cand}: invalid YAML: {exc}") from exc
            if not isinstance(raw, dict):
                raise ModelsConfigError(f"{cand}: top level must be a mapping")
            try:
                cfg = ModelsConfig.model_validate(raw)
            except ValidationError as exc:
                raise ModelsConfigError(f"{cand}: {_format_pydantic_error(exc)}") from exc
            cfg.source_path = str(cand)
            return cfg
    raise ModelsConfigError("models config not found; looked in: " + ", ".join(str(c) for c in candidates))


# --------------------------------------------------------------------------- #
# Provider protocol
# --------------------------------------------------------------------------- #


@dataclass
class ProviderResult:
    """One raw completion."""

    text: str = ""
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str | None = None
    raw: Any = None


@runtime_checkable
class Provider(Protocol):
    """One raw chat completion: no retries, no parsing, no budget.

    `params` keys set by `LLMClient` (all optional): `temperature`, `max_tokens`, `timeout`,
    `api_base`, `api_key_env`, `extra` (dict), `json_schema` (the schema dict, whenever
    structured output is requested), `schema_name`, and `response_format` (OpenAI-style
    json_schema response format, only when native structured output is being used).

    A provider may also define `supports_json_schema(model) -> bool`; without it the client
    assumes no native support and injects the schema into the system prompt. Providers
    signal retryable failures by raising `TransientLLMError`.
    """

    async def chat(self, *, model: str, messages: list[Message], params: dict[str, Any]) -> ProviderResult: ...


_TRANSIENT_NAMES = {
    "RateLimitError", "Timeout", "APITimeoutError", "APIConnectionError", "InternalServerError",
    "ServiceUnavailableError", "BadGatewayError", "TransientLLMError",
}
_PERMANENT_NAMES = {
    "AuthenticationError", "PermissionDeniedError", "BadRequestError", "NotFoundError",
    "ContextWindowExceededError", "ContentPolicyViolationError", "UnprocessableEntityError",
    "InvalidRequestError", "UnsupportedParamsError", "BudgetExceededError",
}
_TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504, 529}


def is_transient_error(exc: BaseException) -> bool:
    """Classify by type name / HTTP status so it works for litellm, openai, httpx and fakes alike."""
    if isinstance(exc, TransientLLMError):
        return True
    if isinstance(exc, (LLMError, BudgetExceeded)):
        return False
    names = {c.__name__ for c in type(exc).__mro__}
    if type(exc).__name__ in _PERMANENT_NAMES:
        return False
    if names & _PERMANENT_NAMES and not (names & {"RateLimitError", "InternalServerError"}):
        return False
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    if names & _TRANSIENT_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status in _TRANSIENT_STATUS


_SCHEMA_REJECTION_NAMES = {"BadRequestError", "UnprocessableEntityError", "UnsupportedParamsError",
                           "InvalidRequestError"}
_NOT_SCHEMA_NAMES = {"ContextWindowExceededError", "ContentPolicyViolationError"}


def _looks_like_schema_rejection(exc: BaseException) -> bool:
    """A 400/422-style rejection, which for a native-schema call usually means "schema not accepted"."""
    for e in (exc, exc.__cause__):
        if e is None:
            continue
        names = {c.__name__ for c in type(e).__mro__}
        if names & _NOT_SCHEMA_NAMES:
            return False
        if names & _SCHEMA_REJECTION_NAMES or getattr(e, "status_code", None) in (400, 422):
            return True
    return False


class LiteLLMProvider:
    """Provider backed by `litellm.acompletion` (Anthropic, OpenAI, Gemini, Ollama, OpenRouter, ...).

    Model strings follow LiteLLM conventions: `anthropic/<id>`, `openai/<id>` (or bare),
    `gemini/<id>`, `ollama_chat/<tag>` + `api_base`, `openrouter/<vendor>/<id>`.
    """

    def __init__(self, *, drop_params: bool = True, local_cost_map: bool = True):
        self.drop_params = drop_params
        self._local_cost_map = local_cost_map
        self._litellm: Any = None

    def _load(self) -> Any:
        if self._litellm is None:
            if self._local_cost_map:
                # use the price map bundled with the installed litellm: no network fetch at import
                os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
            try:
                import litellm
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise LLMError(
                    "litellm is not installed, so real model calls are unavailable. "
                    'Install it with: pip install "agent-forge[llm]"  '
                    "(or select the offline profile: AGENT_FORGE_PROFILE=mock)"
                ) from exc
            self._litellm = litellm
        return self._litellm

    def supports_json_schema(self, model: str) -> bool:
        if model.startswith(("ollama_chat/", "ollama/")):
            # litellm maps response_format json_schema to Ollama's native `format` field even
            # though its capability table reports False for local tags.
            return True
        try:
            return bool(self._load().supports_response_schema(model=model))
        except Exception:  # noqa: BLE001 - capability probing must never break a call
            return False

    async def chat(self, *, model: str, messages: list[Message], params: dict[str, Any]) -> ProviderResult:
        litellm = self._load()
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "drop_params": self.drop_params,
                                  "num_retries": 0}  # retries are owned by LLMClient
        for key in ("temperature", "max_tokens", "timeout", "api_base", "response_format"):
            if params.get(key) is not None:
                kwargs[key] = params[key]
        key_env = params.get("api_key_env")
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise LLMError(f"environment variable {key_env} is not set (API key for model {model})")
            kwargs["api_key"] = key
        kwargs.update(params.get("extra") or {})
        try:
            resp = await litellm.acompletion(**kwargs)
        except Exception as exc:
            detail = _redact(f"{type(exc).__name__}: {exc}", kwargs.get("api_key"))
            if is_transient_error(exc):
                raise TransientLLMError(detail) from exc
            raise LLMError(detail) from exc

        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        message = getattr(choice, "message", None)
        text = getattr(message, "content", None) or ""
        if not text and getattr(message, "tool_calls", None):
            # some providers return forced-JSON output as a tool call
            text = message.tool_calls[0].function.arguments or ""
        u = getattr(resp, "usage", None)
        usage = Usage(
            prompt_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(u, "completion_tokens", 0) or 0),
            cost_usd=self._cost(litellm, resp),
        )
        return ProviderResult(text=text, usage=usage, model=getattr(resp, "model", None) or model,
                              finish_reason=getattr(choice, "finish_reason", None), raw=resp)

    @staticmethod
    def _cost(litellm: Any, resp: Any) -> float:
        try:
            cost = litellm.completion_cost(completion_response=resp)
            return float(cost or 0.0)
        except Exception:  # noqa: BLE001 - unknown / local model: free as far as we can tell
            try:
                return float((getattr(resp, "_hidden_params", None) or {}).get("response_cost") or 0.0)
            except Exception:  # noqa: BLE001
                return 0.0


Responder = Callable[[str, list[Message], dict[str, Any]], Any]


class MockProvider:
    """Deterministic offline provider for tests, demos and the `mock` profile.

    `responder` is either a callable `(model, messages, params) -> str | dict` (may be async)
    or a list of scripted replies consumed in order: dict/list replies are JSON-encoded and an
    `Exception` instance is raised. With no responder it returns a minimal object satisfying
    `params["json_schema"]` when present, otherwise a short fixed string. Every call is
    recorded in `.calls`.
    """

    DEFAULT_TEXT = "mock response"

    def __init__(self, responder: Responder | Sequence[Any] | None = None, cost_per_call: float = 0.0,
                 *, native_json_schema: bool = False):
        self._callable: Responder | None = responder if callable(responder) else None
        self._script: list[Any] | None = (
            list(responder) if responder is not None and not callable(responder) else None
        )
        self.cost_per_call = cost_per_call
        self.native_json_schema = native_json_schema
        self.calls: list[dict[str, Any]] = []

    def supports_json_schema(self, model: str) -> bool:
        return self.native_json_schema

    async def chat(self, *, model: str, messages: list[Message], params: dict[str, Any]) -> ProviderResult:
        self.calls.append({"model": model, "messages": [dict(m) for m in messages], "params": dict(params)})
        if self._callable is not None:
            reply = self._callable(model, messages, params)
            if inspect.isawaitable(reply):
                reply = await reply
        elif self._script is not None:
            if not self._script:
                raise LLMError(f"MockProvider script exhausted after {len(self.calls) - 1} call(s)")
            reply = self._script.pop(0)
        elif params.get("json_schema") is not None:
            reply = stub_from_schema(params["json_schema"])
        else:
            reply = self.DEFAULT_TEXT
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, BaseModel):
            text = reply.model_dump_json()
        elif isinstance(reply, str):
            text = reply
        else:
            text = json.dumps(reply)
        usage = Usage(prompt_tokens=max(1, _prompt_chars(messages) // 4),
                      completion_tokens=max(1, len(text) // 4), cost_usd=self.cost_per_call)
        return ProviderResult(text=text, usage=usage, model=model, finish_reason="stop")


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #

_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model reply.

    Tries, in order: the whole text, fenced code blocks, then the first balanced
    `{...}` / `[...]` found in surrounding prose. Raises `ValueError` if none parses.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("reply was empty; expected a JSON value")
    stripped = text.strip().lstrip("\ufeff")
    candidates = [stripped] + [m.group(2).strip() for m in _FENCE_RE.finditer(stripped)]
    first_error: Exception | None = None
    for cand in candidates:
        try:
            value = json.loads(cand)
        except json.JSONDecodeError as exc:
            first_error = first_error or exc
            continue
        if isinstance(value, (dict, list)):
            return value
    for cand in candidates[1:] + [stripped]:
        found, value = _scan_balanced(cand)
        if found:
            return value
    hint = f" ({first_error})" if first_error else ""
    raise ValueError(f"no parseable JSON object or array found in the reply{hint}")


def _scan_balanced(text: str) -> tuple[bool, Any]:
    """Find the first balanced {...} or [...] span that parses as JSON."""
    i, n = 0, len(text)
    while i < n:
        if text[i] not in "{[":
            i += 1
            continue
        depth, in_str, esc = 0, False, False
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        return True, json.loads(text[i : j + 1])
                    except json.JSONDecodeError:
                        break
        i += 1
    return False, None


def _format_pydantic_error(exc: ValidationError, limit: int = 8) -> str:
    lines = []
    for err in exc.errors()[:limit]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "(root)"
        lines.append(f"{loc}: {err.get('msg', 'invalid')}")
    extra = exc.error_count() - limit
    if extra > 0:
        lines.append(f"... and {extra} more")
    return "; ".join(lines)


def _validate_json_schema(value: Any, schema: dict[str, Any], limit: int = 8) -> str | None:
    """Return None if valid, else a precise multi-error message."""
    import jsonschema

    cls = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    errors = sorted(cls(schema).iter_errors(value), key=lambda e: list(map(str, e.absolute_path)))
    if not errors:
        return None
    lines = []
    for err in errors[:limit]:
        loc = "/".join(str(p) for p in err.absolute_path) or "(root)"
        lines.append(f"{loc}: {err.message}")
    if len(errors) > limit:
        lines.append(f"... and {len(errors) - limit} more")
    return "; ".join(lines)


def _resolve_ref(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    seen = 0
    while isinstance(schema, dict) and "$ref" in schema and seen < 20:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {}
        node: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            node = node.get(part, {}) if isinstance(node, dict) else {}
        schema = {**node, **{k: v for k, v in schema.items() if k != "$ref"}} if isinstance(node, dict) else {}
        seen += 1
    return schema if isinstance(schema, dict) else {}


def stub_from_schema(schema: dict[str, Any], _root: dict[str, Any] | None = None, _depth: int = 0) -> Any:
    """Generate a minimal value that satisfies a JSON Schema.

    Only required properties are emitted; strings are empty (or `minLength` long), numbers sit at
    their minimum, arrays hold `minItems` items, and `const` / `enum` / `default` are honoured.
    Used by `MockProvider` so structured calls work offline without a scripted responder.
    """
    root = _root if _root is not None else schema
    if not isinstance(schema, dict) or _depth > 24:
        return None
    schema = _resolve_ref(schema, root)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    if schema.get("allOf"):
        merged: dict[str, Any] = {k: v for k, v in schema.items() if k != "allOf"}
        for sub in schema["allOf"]:
            sub = _resolve_ref(sub, root)
            for k, v in sub.items():
                if k == "required":
                    merged["required"] = list(dict.fromkeys([*merged.get("required", []), *v]))
                elif k == "properties":
                    merged["properties"] = {**merged.get("properties", {}), **v}
                else:
                    merged.setdefault(k, v)
        return stub_from_schema(merged, root, _depth + 1)
    for key in ("anyOf", "oneOf"):
        if schema.get(key):
            options = [_resolve_ref(o, root) for o in schema[key]]
            non_null = [o for o in options if o.get("type") != "null"]
            return stub_from_schema((non_null or options)[0], root, _depth + 1)

    typ = schema.get("type")
    if isinstance(typ, list):
        typ = next((t for t in typ if t != "null"), typ[0] if typ else None)
    if typ is None:
        typ = "object" if "properties" in schema else "array" if "items" in schema else None

    if typ == "object":
        props = schema.get("properties", {})
        out = {name: stub_from_schema(props.get(name, {}), root, _depth + 1) for name in schema.get("required", [])}
        missing = int(schema.get("minProperties", 0)) - len(out)
        for name in props:
            if missing <= 0:
                break
            if name not in out:
                out[name] = stub_from_schema(props[name], root, _depth + 1)
                missing -= 1
        return out
    if typ == "array":
        items = schema.get("items", {})
        prefix = schema.get("prefixItems", [])
        out_list = [stub_from_schema(p, root, _depth + 1) for p in prefix]
        while len(out_list) < int(schema.get("minItems", 0)):
            out_list.append(stub_from_schema(items if isinstance(items, dict) else {}, root, _depth + 1))
        return out_list
    if typ == "string":
        fmt = schema.get("format")
        base = {"date-time": "1970-01-01T00:00:00Z", "date": "1970-01-01", "time": "00:00:00Z",
                "email": "user@example.com", "uri": "https://example.com", "url": "https://example.com",
                "uuid": "00000000-0000-0000-0000-000000000000"}.get(fmt, "")
        min_len = int(schema.get("minLength", 0))
        return base if len(base) >= min_len else base + "x" * (min_len - len(base))
    if typ in ("integer", "number"):
        value: float = 0
        if "minimum" in schema:
            value = max(value, schema["minimum"])
        if "exclusiveMinimum" in schema and not isinstance(schema["exclusiveMinimum"], bool):
            ex = schema["exclusiveMinimum"]
            if value <= ex:
                value = (int(ex) + 1) if typ == "integer" else ex + 1
        if "maximum" in schema:
            value = min(value, schema["maximum"])
        if "exclusiveMaximum" in schema and not isinstance(schema["exclusiveMaximum"], bool):
            ex = schema["exclusiveMaximum"]
            if value >= ex:
                value = (int(ex) - 1) if typ == "integer" else ex - 1
        mult = schema.get("multipleOf")
        if mult and value % mult:
            value = (value // mult + 1) * mult
        if typ == "integer":
            return int(-(-value // 1))  # ceil, so a fractional minimum is respected
        return float(value) if isinstance(value, float) else value
    if typ == "boolean":
        return False
    if typ == "null":
        return None
    return {}


def _is_strict_compatible(schema: Any, _depth: int = 0) -> bool:
    """True if every object node closes `additionalProperties` and requires all its properties.

    OpenAI-style `strict: true` rejects schemas that do not, so strict is requested only when safe.
    """
    if _depth > 40:
        return False
    if isinstance(schema, list):
        return all(_is_strict_compatible(s, _depth + 1) for s in schema)
    if not isinstance(schema, dict):
        return True
    if schema.get("type") == "object" or "properties" in schema:
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            return False
        if set(schema.get("required", [])) != set(props):
            return False
    for key in ("properties", "$defs", "definitions"):
        if not all(_is_strict_compatible(v, _depth + 1) for v in (schema.get(key) or {}).values()):
            return False
    for key in ("items", "anyOf", "oneOf", "allOf", "prefixItems"):
        if key in schema and not _is_strict_compatible(schema[key], _depth + 1):
            return False
    return True


def _prompt_chars(messages: Sequence[Message]) -> int:
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return total


def _redact(text: str, *secrets: str | None) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    # generic key-looking tokens (sk-..., AIza..., Bearer ...)
    text = re.sub(r"\b(sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{20,})", "***", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}", r"\1***", text)
    return text[:600]


def _schema_instruction(schema: dict[str, Any]) -> str:
    return (
        "Respond with a single JSON value that conforms to the JSON Schema below. "
        "Output only the JSON: no prose, no explanation, no markdown code fences.\n"
        "JSON Schema:\n" + json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    )


def _inject_system(messages: list[Message], instruction: str) -> list[Message]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + instruction
    else:
        out.insert(0, {"role": "system", "content": instruction})
    return out


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


@dataclass
class _Target:
    """A concrete model to try (the role's primary model or one of its fallbacks)."""

    cfg: RoleConfig
    is_fallback: bool = False


class LLMClient:
    """Implements `types.LLM`. See the module docstring for behaviour."""

    def __init__(
        self,
        config: ModelsConfig,
        *,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
        provider: Provider | None = None,
        profile: str | None = None,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
        rng: Callable[[], float] | None = None,
        mock_provider: Provider | None = None,
    ):
        """``provider`` answers for EVERY model (tests, custom transports). ``mock_provider`` answers
        only for ``mock/...`` models - e.g. a workflow pack's offline responder - so it can never
        stand in for a real model while the trace names that real model."""
        self.config = config
        self.budget = budget
        self.tracer: Tracer = tracer or NullTracer()
        self.profile = config.active_profile_name(profile)
        self._explicit_provider = provider
        self._mock: Provider | None = mock_provider
        self._litellm: LiteLLMProvider | None = None
        self._sleep = sleep or asyncio.sleep
        self._rng = rng or random.random
        self._no_native: set[str] = set()  # models whose native schema mode was rejected at runtime

    # -- provider selection -------------------------------------------------- #

    @property
    def provider(self) -> Provider:
        """The provider used for the active profile's worker role (for inspection in tests)."""
        return self._provider_for(self.config.resolve_role(FALLBACK_ROLE, self.profile)[1].model)

    def _provider_for(self, model: str) -> Provider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        if model.startswith(MOCK_PREFIX):
            if self._mock is None:
                self._mock = MockProvider()
            return self._mock
        if self._litellm is None:
            self._litellm = LiteLLMProvider()
        return self._litellm

    def _native_supported(self, provider: Provider, cfg: RoleConfig) -> bool:
        if cfg.model in self._no_native:
            return False
        if cfg.native_json_schema is not None:
            return cfg.native_json_schema
        probe = getattr(provider, "supports_json_schema", None)
        if probe is None:
            return False
        try:
            return bool(probe(cfg.model))
        except Exception:  # noqa: BLE001
            return False

    # -- public API ---------------------------------------------------------- #

    async def complete(
        self,
        role: str,
        messages: list[Message],
        *,
        response_model: type[BaseModel] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        node_id: str = "",
    ) -> LLMResponse:
        resolved_role, cfg = self.config.resolve_role(role, self.profile)
        schema: dict[str, Any] | None = None
        schema_name = "response"
        if response_model is not None:
            schema = response_model.model_json_schema()
            schema_name = re.sub(r"[^A-Za-z0-9_-]", "_", response_model.__name__)[:64] or "response"
        elif json_schema is not None:
            schema = json_schema
            title = json_schema.get("title") if isinstance(json_schema, dict) else None
            if isinstance(title, str) and title:
                schema_name = re.sub(r"[^A-Za-z0-9_-]", "_", title)[:64]
        structured = schema is not None

        targets = [_Target(cfg)] + [_Target(self._fallback_cfg(cfg, fb), True) for fb in cfg.fallbacks]
        base_messages = [dict(m) for m in messages]
        convo = base_messages
        total = Usage()
        state = {"retries": 0, "model": cfg.model, "fallback": False}
        attempts = 0
        max_attempts = 1 + (self.config.defaults.json_repair_retries if structured else 0)
        last_text, last_error = "", ""
        started = time.monotonic()

        def trace(ok: bool, error: str | None = None) -> None:
            data: dict[str, Any] = {
                "role": role, "resolved_role": resolved_role, "profile": self.profile, "model": state["model"],
                "node_id": node_id, "prompt_tokens": total.prompt_tokens,
                "completion_tokens": total.completion_tokens, "cost_usd": round(total.cost_usd, 8),
                "attempts": attempts, "ok": ok, "structured": structured, "retries": state["retries"],
                "fallback": state["fallback"], "prompt_chars": _prompt_chars(base_messages),
                "duration_ms": int((time.monotonic() - started) * 1000),
            }
            if error:
                data["error"] = _redact(error)
            with contextlib.suppress(Exception):  # tracing must never break a call
                self.tracer.emit("llm.call", **data)

        try:
            while True:
                attempts += 1
                result, usage = await self._call_with_resilience(
                    targets, convo, schema=schema, schema_name=schema_name,
                    temperature=temperature, max_tokens=max_tokens, state=state, total_ref=total,
                )
                total = total + usage
                last_text = result.text
                if not structured:
                    trace(True)
                    return LLMResponse(text=result.text, parsed=None, model=state["model"], role=resolved_role,
                                       usage=total, attempts=attempts)
                parsed, last_error = self._parse(result.text, response_model, schema)
                if not last_error:
                    trace(True)
                    return LLMResponse(text=result.text, parsed=parsed, model=state["model"], role=resolved_role,
                                       usage=total, attempts=attempts)
                if attempts >= max_attempts:
                    break
                convo = base_messages + [
                    {"role": "assistant", "content": result.text or "(empty reply)"},
                    {"role": "user", "content": self._repair_prompt(last_error)},
                ]
        except BudgetExceeded as exc:
            total = state.get("usage_so_far", total)
            trace(False, f"BudgetExceeded: {exc}")
            raise
        except LLMError as exc:
            total = state.get("usage_so_far", total)
            trace(False, f"{type(exc).__name__}: {exc}")
            raise

        msg = (f"model {state['model']!r} (role {resolved_role!r}) did not return valid structured output "
               f"after {attempts} attempt(s): {last_error}")
        trace(False, f"StructuredOutputError: {last_error}")
        raise StructuredOutputError(msg, last_text=last_text, error=last_error, attempts=attempts, usage=total)

    # -- internals ----------------------------------------------------------- #

    @staticmethod
    def _fallback_cfg(primary: RoleConfig, fb: str | dict[str, Any]) -> RoleConfig:
        if isinstance(fb, str):
            fb = {"model": fb}
        if "model" not in fb:
            raise ModelsConfigError(f"fallback entry for {primary.model!r} has no 'model': {fb!r}")
        update: dict[str, Any] = {"fallbacks": []}
        if _vendor(fb["model"]) != _vendor(primary.model):
            update.update(api_base=None, api_key_env=None, native_json_schema=None)
        # prices never carry over to a different model
        update.update(cost_per_1k_input=None, cost_per_1k_output=None)
        update.update(fb)
        return RoleConfig.model_validate({**primary.model_dump(), **update})

    @staticmethod
    def _repair_prompt(error: str) -> str:
        return (
            "Your previous reply could not be accepted.\n"
            f"Problem: {error}\n"
            "Reply again with ONLY the corrected JSON value that conforms to the schema: "
            "no prose, no markdown code fences."
        )

    @staticmethod
    def _parse(text: str, response_model: type[BaseModel] | None, schema: dict[str, Any] | None) -> tuple[Any, str]:
        """Return `(parsed, "")` on success or `(None, error_message)`."""
        try:
            value = extract_json(text)
        except ValueError as exc:
            return None, f"invalid JSON: {exc}"
        if response_model is not None:
            try:
                return response_model.model_validate(value), ""
            except ValidationError as exc:
                return None, f"JSON does not match the schema: {_format_pydantic_error(exc)}"
        assert schema is not None
        try:
            error = _validate_json_schema(value, schema)
        except Exception as exc:
            raise LLMError(f"json_schema is not a valid JSON Schema: {exc}") from exc
        if error:
            return None, f"JSON does not match the schema: {error}"
        return value, ""

    async def _call_with_resilience(
        self, targets: list[_Target], convo: list[Message], *, schema: dict[str, Any] | None, schema_name: str,
        temperature: float | None, max_tokens: int | None, state: dict[str, Any], total_ref: Usage,
    ) -> tuple[ProviderResult, Usage]:
        """One logical completion: transient retries per model, then the next fallback model."""
        defaults = self.config.defaults
        last_exc: Exception | None = None
        for target in targets:
            cfg = target.cfg
            provider = self._provider_for(cfg.model)
            state["model"], state["fallback"] = cfg.model, target.is_fallback
            retry = 0
            while True:
                native = schema is not None and self._native_supported(provider, cfg)
                call_messages, params = self._build_call(cfg, convo, schema, schema_name, native,
                                                         temperature, max_tokens)
                if self.budget is not None:
                    self.budget.check_cost()
                try:
                    result = await asyncio.wait_for(
                        provider.chat(model=cfg.model, messages=call_messages, params=params),
                        timeout=params["timeout"] + 5.0,
                    )
                except BudgetExceeded:
                    raise
                except Exception as exc:
                    if is_transient_error(exc):
                        last_exc = exc
                        if retry < defaults.transient_retries:
                            retry += 1
                            state["retries"] += 1
                            await self._sleep(self._backoff(retry - 1))
                            continue
                        break  # this model is out of retries: try the next fallback
                    if native and _looks_like_schema_rejection(exc):
                        # the provider rejected the native schema: degrade to prompt-injected schema
                        self._no_native.add(cfg.model)
                        state["retries"] += 1
                        continue
                    detail = _redact(f"{type(exc).__name__}: {exc}")
                    raise LLMError(f"model {cfg.model!r} failed: {detail}") from exc
                usage = self._apply_cost_override(cfg, result.usage)
                state["usage_so_far"] = total_ref + usage
                if self.budget is not None:
                    self.budget.record_usage(usage)
                return result, usage
        tried = ", ".join(t.cfg.model for t in targets)
        detail = _redact(f"{type(last_exc).__name__}: {last_exc}") if last_exc else "unknown error"
        raise LLMError(f"all models failed after retries (tried: {tried}); last error: {detail}") from last_exc

    def _build_call(
        self, cfg: RoleConfig, convo: list[Message], schema: dict[str, Any] | None, schema_name: str,
        native: bool, temperature: float | None, max_tokens: int | None,
    ) -> tuple[list[Message], dict[str, Any]]:
        params: dict[str, Any] = {
            "temperature": temperature if temperature is not None else cfg.temperature,
            "max_tokens": max_tokens if max_tokens is not None else cfg.max_tokens,
            "timeout": cfg.timeout_s if cfg.timeout_s is not None else self.config.defaults.timeout_s,
            "api_base": cfg.api_base,
            "api_key_env": cfg.api_key_env,
            "extra": dict(cfg.extra),
        }
        call_messages = convo
        if schema is not None:
            params["json_schema"] = schema
            params["schema_name"] = schema_name
            if native:
                params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": schema, "strict": _is_strict_compatible(schema)},
                }
            else:
                call_messages = _inject_system(convo, _schema_instruction(schema))
        return call_messages, params

    @staticmethod
    def _apply_cost_override(cfg: RoleConfig, usage: Usage) -> Usage:
        if cfg.cost_per_1k_input is None and cfg.cost_per_1k_output is None:
            return usage
        cost = (usage.prompt_tokens / 1000.0) * (cfg.cost_per_1k_input or 0.0) + (
            usage.completion_tokens / 1000.0
        ) * (cfg.cost_per_1k_output or 0.0)
        return usage.model_copy(update={"cost_usd": cost})

    def _backoff(self, retry: int) -> float:
        """Exponential backoff with full jitter in [0.5x, 1.0x] of the capped delay."""
        d = self.config.defaults
        delay = min(d.backoff_max_s, d.backoff_base_s * (2**retry))
        return delay * (0.5 + 0.5 * self._rng())
