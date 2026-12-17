"""Offline tests for runtime/llm.py (MockProvider and fake providers only; no network)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import jsonschema
import pytest
from pydantic import BaseModel, Field

from agent_forge.runtime import llm as llm_mod
from agent_forge.runtime.llm import (
    LiteLLMProvider,
    LLMClient,
    LLMError,
    MockProvider,
    ModelsConfig,
    ModelsConfigError,
    ProviderResult,
    StructuredOutputError,
    TransientLLMError,
    extract_json,
    load_models_config,
    stub_from_schema,
)
from agent_forge.runtime.types import LLM, Budget, BudgetExceeded, Usage

REPO_ROOT = Path(__file__).resolve().parents[2]


class Answer(BaseModel):
    title: str
    score: int = Field(ge=1, le=5)
    tags: list[str] = Field(default_factory=list)


class ListTracer:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append((kind, data))


class RateLimitError(Exception):
    """Name-matched as transient, like litellm.RateLimitError."""


class AuthenticationError(Exception):
    """Name-matched as permanent."""


def make_config(**defaults: Any) -> ModelsConfig:
    return ModelsConfig.model_validate(
        {
            "default_profile": "test",
            "defaults": {"backoff_base_s": 1.0, "backoff_max_s": 8.0, **defaults},
            "profiles": {
                "test": {
                    "roles": {
                        "orchestrator": {"model": "fake/big", "temperature": 0.7, "max_tokens": 111},
                        "worker": {"model": "fake/small", "fallbacks": ["fake/backup"]},
                        "verifier": {"model": "fake/check", "temperature": 0.0},
                    }
                },
                "alt": {"roles": {"worker": {"model": "alt/worker"}}},
                "mock": {"roles": {"worker": {"model": "mock/worker"}}},
            },
        }
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("AGENT_FORGE_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def sleeps() -> list[float]:
    return []


def make_client(provider: Any, sleeps: list[float] | None = None, **kw: Any) -> LLMClient:
    async def fake_sleep(delay: float) -> None:
        if sleeps is not None:
            sleeps.append(delay)

    return LLMClient(kw.pop("config", make_config()), provider=provider, sleep=fake_sleep, rng=lambda: 1.0, **kw)


USER = [{"role": "user", "content": "hello"}]


# --------------------------------------------------------------------------- #
# Config / routing
# --------------------------------------------------------------------------- #


def test_client_satisfies_llm_protocol() -> None:
    assert isinstance(make_client(MockProvider()), LLM)


async def test_role_routing_uses_role_model_and_params() -> None:
    mock = MockProvider()
    client = make_client(mock)
    resp = await client.complete("orchestrator", USER)
    assert resp.model == "fake/big" and resp.role == "orchestrator"
    assert resp.text == MockProvider.DEFAULT_TEXT and resp.parsed is None and resp.attempts == 1
    call = mock.calls[0]
    assert call["model"] == "fake/big"
    assert call["params"]["temperature"] == 0.7 and call["params"]["max_tokens"] == 111
    await client.complete("verifier", USER, temperature=0.9, max_tokens=5)
    assert mock.calls[1]["model"] == "fake/check"
    assert mock.calls[1]["params"]["temperature"] == 0.9 and mock.calls[1]["params"]["max_tokens"] == 5


async def test_unknown_role_falls_back_to_worker() -> None:
    mock = MockProvider()
    resp = await make_client(mock).complete("summarizer", USER)
    assert resp.model == "fake/small" and resp.role == "worker"


async def test_profile_selected_by_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_FORGE_PROFILE", "alt")
    mock = MockProvider()
    client = make_client(mock)
    assert client.profile == "alt"
    assert (await client.complete("worker", USER)).model == "alt/worker"
    # a role missing from the profile falls back to its worker
    assert (await client.complete("verifier", USER)).model == "alt/worker"


def test_unknown_profile_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_FORGE_PROFILE", "nope")
    with pytest.raises(ModelsConfigError, match="unknown model profile 'nope'"):
        make_client(MockProvider())


async def test_role_model_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_FORGE_MODEL_VERIFIER", "other/model")
    mock = MockProvider()
    assert (await make_client(mock).complete("verifier", USER)).model == "other/model"
    assert (await make_client(mock).complete("worker", USER)).model == "fake/small"


async def test_mock_profile_auto_selects_mock_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_FORGE_PROFILE", "mock")
    client = LLMClient(make_config())
    assert isinstance(client.provider, MockProvider)
    resp = await client.complete("worker", USER, response_model=Answer)
    assert isinstance(resp.parsed, Answer) and resp.parsed.score == 1
    assert resp.usage.cost_usd == 0.0


def test_non_mock_profile_defaults_to_litellm_provider_lazily() -> None:
    client = LLMClient(make_config())
    assert isinstance(client.provider, LiteLLMProvider)
    assert client.provider._litellm is None  # not imported until the first call


def test_shipped_models_yaml_and_packaged_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = load_models_config(REPO_ROOT / "models.yaml")
    assert shipped.default_profile == "mock"
    assert {"anthropic", "openai", "gemini", "openrouter", "local-ollama", "mixed", "mock"} <= set(shipped.profiles)
    for name, profile in shipped.profiles.items():
        assert {"orchestrator", "worker", "verifier"} <= set(profile.roles), name
    assert all(r.model.startswith("mock/") for r in shipped.profiles["mock"].roles.values())
    ollama = shipped.profiles["local-ollama"].roles["worker"]
    assert ollama.model.startswith("ollama_chat/") and ollama.api_base
    mixed = shipped.profiles["mixed"].roles
    vendors = {mixed[r].model.split("/")[0] for r in ("orchestrator", "worker", "verifier")}
    assert len(vendors) == 3
    assert shipped.defaults.json_repair_retries == 2

    packaged = REPO_ROOT / "src" / "agent_forge" / "models.default.yaml"
    assert packaged.read_text() == (REPO_ROOT / "models.yaml").read_text()

    # search order: no explicit path, no env, no ./models.yaml -> packaged default
    monkeypatch.chdir(tmp_path)
    assert Path(load_models_config().source_path) == packaged
    # ./models.yaml beats the packaged default
    (tmp_path / "models.yaml").write_text("default_profile: p\nprofiles: {p: {roles: {worker: {model: x/y}}}}\n")
    assert load_models_config().default_profile == "p"
    # $AGENT_FORGE_MODELS beats ./models.yaml
    other = tmp_path / "other.yaml"
    other.write_text("default_profile: q\nprofiles: {q: {roles: {worker: {model: x/z}}}}\n")
    monkeypatch.setenv("AGENT_FORGE_MODELS", str(other))
    assert load_models_config().default_profile == "q"


def test_bad_models_yaml_reports_location(tmp_path: Path) -> None:
    bad = tmp_path / "models.yaml"
    bad.write_text("profiles: {p: {roles: {worker: {temperature: 1}}}}\n")
    with pytest.raises(ModelsConfigError, match="profiles.p.roles.worker.model"):
        load_models_config(bad)
    with pytest.raises(ModelsConfigError, match="not found"):
        load_models_config(tmp_path / "missing.yaml")


# --------------------------------------------------------------------------- #
# Structured output
# --------------------------------------------------------------------------- #


async def test_structured_pydantic_happy_path() -> None:
    mock = MockProvider([{"title": "t", "score": 3, "tags": ["a"]}])
    resp = await make_client(mock).complete("worker", USER, response_model=Answer)
    assert resp.parsed == Answer(title="t", score=3, tags=["a"])
    assert resp.attempts == 1 and resp.model == "fake/small"
    # no native support on MockProvider -> schema injected into a system message
    sent = mock.calls[0]["messages"]
    assert sent[0]["role"] == "system" and '"score"' in sent[0]["content"]
    assert "response_format" not in mock.calls[0]["params"]
    assert mock.calls[0]["params"]["json_schema"]["title"] == "Answer"


async def test_schema_appended_to_existing_system_message_without_mutating_input() -> None:
    mock = MockProvider([{"title": "t", "score": 3}])
    messages = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "go"}]
    await make_client(mock).complete("worker", messages, response_model=Answer)
    sent = mock.calls[0]["messages"]
    assert len(sent) == 2 and sent[0]["content"].startswith("Be terse.") and "JSON Schema" in sent[0]["content"]
    assert messages[0]["content"] == "Be terse."


async def test_native_response_format_used_when_provider_supports_it() -> None:
    mock = MockProvider([{"title": "t", "score": 3}], native_json_schema=True)
    await make_client(mock).complete("worker", USER, response_model=Answer)
    call = mock.calls[0]
    rf = call["params"]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["name"] == "Answer"
    assert rf["json_schema"]["schema"]["properties"]["score"]["minimum"] == 1
    assert rf["json_schema"]["strict"] is False  # `tags` has a default, so not strict-compatible
    assert call["messages"] == USER  # nothing injected

    strict_schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"],
                     "additionalProperties": False}
    mock2 = MockProvider([{"a": "x"}], native_json_schema=True)
    await make_client(mock2).complete("worker", USER, json_schema=strict_schema)
    assert mock2.calls[0]["params"]["response_format"]["json_schema"]["strict"] is True


async def test_native_schema_rejection_degrades_to_prompt_injection() -> None:
    class BadRequestError(Exception):
        status_code = 400

    class Picky(MockProvider):
        async def chat(self, *, model: str, messages: list, params: dict) -> ProviderResult:
            if "response_format" in params:
                self.calls.append({"model": model, "messages": messages, "params": params})
                raise BadRequestError("schema too complex")
            return await super().chat(model=model, messages=messages, params=params)

    picky = Picky(native_json_schema=True)
    client = make_client(picky)
    resp = await client.complete("worker", USER, response_model=Answer)
    assert isinstance(resp.parsed, Answer)
    assert len(picky.calls) == 2 and "response_format" not in picky.calls[1]["params"]
    await client.complete("worker", USER, response_model=Answer)
    assert len(picky.calls) == 3  # remembered: no second native attempt


@pytest.mark.parametrize(
    "reply",
    [
        'Sure! Here is the result:\n```json\n{"title": "t", "score": 2}\n```\nHope that helps.',
        '```\n{"title": "t", "score": 2}\n```',
        'The answer is {"title": "t", "score": 2} as requested {not json}.',
        'Note {this is not json} but this is: {"title": "t", "score": 2, "tags": []} done',
        '\ufeff  {"title": "t", "score": 2}  ',
    ],
)
async def test_json_wrapped_in_prose_or_fences(reply: str) -> None:
    resp = await make_client(MockProvider([reply])).complete("worker", USER, response_model=Answer)
    assert resp.parsed.title == "t" and resp.parsed.score == 2 and resp.attempts == 1


def test_extract_json_edge_cases() -> None:
    assert extract_json('x {"a": "has } brace and \\" quote"} y') == {"a": "has } brace and \" quote"}
    assert extract_json("prefix [1, 2, {\"a\": [3]}] suffix") == [1, 2, {"a": [3]}]
    assert extract_json('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    for bad in ["", "   ", "no json here", '{"a": 1', "42"]:
        with pytest.raises(ValueError):
            extract_json(bad)


async def test_malformed_json_repaired_on_retry() -> None:
    mock = MockProvider(['{"title": "t", "score": ', {"title": "t", "score": 4}], cost_per_call=0.01)
    budget = Budget(cost_cap_usd=1.0)
    resp = await make_client(mock, budget=budget).complete("worker", USER, response_model=Answer)
    assert resp.parsed.score == 4 and resp.attempts == 2
    assert resp.usage.cost_usd == pytest.approx(0.02)
    per_call = [Usage(prompt_tokens=max(1, llm_mod._prompt_chars(c["messages"]) // 4)) for c in mock.calls]
    assert resp.usage.prompt_tokens == sum(u.prompt_tokens for u in per_call)
    assert budget.cost_usd == pytest.approx(0.02) and budget.prompt_tokens == resp.usage.prompt_tokens
    # the repair turn carries the bad reply and the precise error
    repair = mock.calls[1]["messages"]
    assert repair[-2] == {"role": "assistant", "content": '{"title": "t", "score": '}
    assert repair[-1]["role"] == "user" and "invalid JSON" in repair[-1]["content"]


async def test_schema_violation_repair_message_names_the_field() -> None:
    mock = MockProvider([{"title": "t", "score": 9}, {"title": "t", "score": 5}])
    resp = await make_client(mock).complete("worker", USER, response_model=Answer)
    assert resp.attempts == 2 and resp.parsed.score == 5
    assert "score" in mock.calls[1]["messages"][-1]["content"]
    assert "less than or equal to 5" in mock.calls[1]["messages"][-1]["content"]


async def test_repair_exhaustion_raises_structured_output_error() -> None:
    mock = MockProvider(["nope", "still nope", '{"title": 1}', "unused"], cost_per_call=0.5)
    tracer = ListTracer()
    with pytest.raises(StructuredOutputError) as info:
        await make_client(mock, tracer=tracer).complete("worker", USER, response_model=Answer)
    err = info.value
    assert isinstance(err, LLMError)
    assert err.attempts == 3 and len(mock.calls) == 3  # 1 + json_repair_retries(2)
    assert err.last_text == '{"title": 1}' and "score" in err.error
    assert err.usage.cost_usd == pytest.approx(1.5)
    kind, data = tracer.events[-1]
    assert kind == "llm.call" and data["ok"] is False and data["attempts"] == 3 and "error" in data


async def test_json_repair_retries_is_configurable() -> None:
    mock = MockProvider(["bad", "bad"])
    with pytest.raises(StructuredOutputError):
        await make_client(mock, config=make_config(json_repair_retries=0)).complete(
            "worker", USER, response_model=Answer
        )
    assert len(mock.calls) == 1


async def test_raw_json_schema_validation() -> None:
    schema = {
        "type": "object",
        "properties": {"verdict": {"enum": ["pass", "fail"]}, "notes": {"type": "array", "items": {"type": "string"}}},
        "required": ["verdict"],
        "additionalProperties": False,
    }
    mock = MockProvider([{"verdict": "maybe"}, {"verdict": "pass", "notes": ["ok"]}])
    resp = await make_client(mock).complete("verifier", USER, json_schema=schema)
    assert resp.parsed == {"verdict": "pass", "notes": ["ok"]} and isinstance(resp.parsed, dict)
    assert resp.attempts == 2
    assert "verdict" in mock.calls[1]["messages"][-1]["content"]
    assert "'maybe' is not one of" in mock.calls[1]["messages"][-1]["content"]

    array_schema = {"type": "array", "items": {"type": "integer"}, "minItems": 1}
    resp = await make_client(MockProvider(["Here: [1, 2, 3]"])).complete("worker", USER, json_schema=array_schema)
    assert resp.parsed == [1, 2, 3]


# --------------------------------------------------------------------------- #
# Resilience
# --------------------------------------------------------------------------- #


async def test_transient_error_retried_then_succeeds(sleeps: list[float]) -> None:
    mock = MockProvider([RateLimitError("slow down"), TransientLLMError("503"), TimeoutError(), "fine"])
    tracer = ListTracer()
    resp = await make_client(mock, sleeps, tracer=tracer).complete("worker", USER)
    assert resp.text == "fine" and resp.attempts == 1 and resp.model == "fake/small"
    assert len(mock.calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]  # exponential; rng fixed at 1.0 -> no jitter reduction
    assert tracer.events[-1][1]["retries"] == 3 and tracer.events[-1][1]["fallback"] is False


async def test_backoff_is_jittered_and_capped() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    cfg = make_config(transient_retries=6)
    mock = MockProvider([TransientLLMError("x")] * 6 + ["ok"])
    client = LLMClient(cfg, provider=mock, sleep=fake_sleep, rng=lambda: 0.0)
    await client.complete("orchestrator", USER)
    assert sleeps == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]  # half of min(8, 2^n)


async def test_fallback_model_used_after_primary_keeps_failing(sleeps: list[float]) -> None:
    def responder(model: str, messages: list, params: dict) -> Any:
        if model == "fake/small":
            raise RateLimitError("primary overloaded")
        return {"title": "from backup", "score": 1}

    mock = MockProvider(responder)
    tracer = ListTracer()
    resp = await make_client(mock, sleeps, tracer=tracer).complete("worker", USER, response_model=Answer)
    assert resp.model == "fake/backup" and resp.parsed.title == "from backup"
    assert [c["model"] for c in mock.calls] == ["fake/small"] * 4 + ["fake/backup"]  # 1 + 3 retries, then fallback
    assert len(sleeps) == 3
    data = tracer.events[-1][1]
    assert data["model"] == "fake/backup" and data["fallback"] is True and data["ok"] is True


async def test_all_models_failing_raises_llm_error(sleeps: list[float]) -> None:
    mock = MockProvider(lambda *a: (_ for _ in ()).throw(TransientLLMError("down")))
    tracer = ListTracer()
    with pytest.raises(LLMError, match="all models failed.*fake/small, fake/backup") as info:
        await make_client(mock, sleeps, tracer=tracer).complete("worker", USER)
    assert not isinstance(info.value, StructuredOutputError)
    assert len(mock.calls) == 8
    assert tracer.events[-1][1]["ok"] is False


async def test_non_transient_error_raises_immediately_without_fallback(sleeps: list[float]) -> None:
    mock = MockProvider([AuthenticationError("bad key sk-abcdefghijklmnop1234"), "never"])
    tracer = ListTracer()
    with pytest.raises(LLMError, match="AuthenticationError") as info:
        await make_client(mock, sleeps, tracer=tracer).complete("worker", USER)
    assert len(mock.calls) == 1 and sleeps == []
    assert "sk-abcdefghijklmnop1234" not in str(info.value)
    assert "sk-abcdefghijklmnop1234" not in json.dumps(tracer.events)


async def test_slow_provider_times_out_as_transient(sleeps: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    class Slow(MockProvider):
        async def chat(self, *, model: str, messages: list, params: dict) -> ProviderResult:
            if model == "fake/small":
                self.calls.append({"model": model})
                await asyncio.sleep(5)
            return await super().chat(model=model, messages=messages, params=params)

    cfg = make_config(transient_retries=0)
    cfg.profiles["test"].roles["worker"].timeout_s = -4.99  # +5s grace -> 10ms effective
    slow = Slow()
    resp = await make_client(slow, sleeps, config=cfg).complete("worker", USER)
    assert resp.model == "fake/backup"


# --------------------------------------------------------------------------- #
# Budget, cost, tracing
# --------------------------------------------------------------------------- #


async def test_budget_cost_cap_raises_and_blocks_further_calls() -> None:
    mock = MockProvider(cost_per_call=0.4)
    budget = Budget(cost_cap_usd=1.0)
    tracer = ListTracer()
    client = make_client(mock, budget=budget, tracer=tracer)
    await client.complete("worker", USER)
    await client.complete("worker", USER)
    with pytest.raises(BudgetExceeded):  # third call pushes spend to 1.2 > 1.0
        await client.complete("worker", USER)
    assert len(mock.calls) == 3 and budget.cost_usd == pytest.approx(1.2)
    assert tracer.events[-1][1]["ok"] is False and tracer.events[-1][1]["cost_usd"] == pytest.approx(0.4)
    assert "BudgetExceeded" in tracer.events[-1][1]["error"]
    with pytest.raises(BudgetExceeded):  # now blocked before reaching the provider
        await client.complete("worker", USER)
    assert len(mock.calls) == 3


async def test_budget_stops_json_repair_loop() -> None:
    mock = MockProvider(["bad", "bad", "bad"], cost_per_call=0.6)
    budget = Budget(cost_cap_usd=1.0)
    with pytest.raises(BudgetExceeded):
        await make_client(mock, budget=budget).complete("worker", USER, response_model=Answer)
    assert len(mock.calls) == 2


async def test_cost_override_from_models_yaml() -> None:
    cfg = make_config()
    role = cfg.profiles["test"].roles["verifier"]
    role.cost_per_1k_input, role.cost_per_1k_output = 1.0, 2.0

    class Fixed:
        async def chat(self, *, model: str, messages: list, params: dict) -> ProviderResult:
            return ProviderResult(text="ok", usage=Usage(prompt_tokens=500, completion_tokens=250, cost_usd=99.0))

    resp = await make_client(Fixed(), config=cfg).complete("verifier", USER)
    assert resp.usage.cost_usd == pytest.approx(0.5 + 0.5)
    resp = await make_client(Fixed(), config=cfg).complete("worker", USER)
    assert resp.usage.cost_usd == pytest.approx(99.0)


async def test_tracer_receives_llm_call_events() -> None:
    mock = MockProvider(["garbage", {"title": "t", "score": 2}], cost_per_call=0.25)
    tracer = ListTracer()
    secret_prompt = [{"role": "user", "content": "TOP-SECRET-PROMPT-BODY"}]
    await make_client(mock, tracer=tracer).complete("worker", secret_prompt, response_model=Answer, node_id="n1")
    await make_client(MockProvider(), tracer=tracer).complete("orchestrator", USER)
    assert [k for k, _ in tracer.events] == ["llm.call", "llm.call"]
    first, second = tracer.events[0][1], tracer.events[1][1]
    assert first["role"] == "worker" and first["model"] == "fake/small" and first["node_id"] == "n1"
    assert first["attempts"] == 2 and first["ok"] is True and first["structured"] is True
    assert first["cost_usd"] == pytest.approx(0.5)
    assert first["prompt_tokens"] > 0 and first["completion_tokens"] > 0
    assert first["prompt_chars"] == len("TOP-SECRET-PROMPT-BODY")
    assert "error" not in first
    assert second["structured"] is False and second["attempts"] == 1 and second["node_id"] == ""
    assert "TOP-SECRET-PROMPT-BODY" not in json.dumps(tracer.events)
    assert not {"kind", "seq", "ts", "prev", "run_id"} & set(first)  # reserved by FileTracer


async def test_tracer_failure_does_not_break_the_call() -> None:
    class Broken:
        def emit(self, kind: str, **data: Any) -> None:
            raise OSError("disk full")

    assert (await make_client(MockProvider(), tracer=Broken()).complete("worker", USER)).text


# --------------------------------------------------------------------------- #
# MockProvider and schema stubs
# --------------------------------------------------------------------------- #


async def test_mock_provider_modes() -> None:
    seen: list[str] = []

    async def responder(model: str, messages: list, params: dict) -> dict:
        seen.append(model)
        return {"echo": messages[-1]["content"]}

    result = await MockProvider(responder).chat(model="m", messages=USER, params={})
    assert json.loads(result.text) == {"echo": "hello"} and seen == ["m"]
    assert result.usage.prompt_tokens >= 1 and result.usage.completion_tokens >= 1

    scripted = MockProvider(["a", {"b": 1}, ValueError("boom")], cost_per_call=0.1)
    assert (await scripted.chat(model="m", messages=USER, params={})).text == "a"
    second = await scripted.chat(model="m", messages=USER, params={})
    assert json.loads(second.text) == {"b": 1} and second.usage.cost_usd == 0.1
    with pytest.raises(ValueError, match="boom"):
        await scripted.chat(model="m", messages=USER, params={})
    with pytest.raises(LLMError, match="script exhausted"):
        await scripted.chat(model="m", messages=USER, params={})
    assert len(scripted.calls) == 4 and scripted.calls[0]["model"] == "m"

    default = MockProvider()
    assert (await default.chat(model="m", messages=USER, params={})).text == MockProvider.DEFAULT_TEXT
    stub = await default.chat(model="m", messages=USER, params={"json_schema": Answer.model_json_schema()})
    assert Answer.model_validate_json(stub.text) == Answer(title="", score=1)


class Inner(BaseModel):
    kind: Literal["alpha", "beta"]
    weight: float = Field(gt=0)
    label: str = Field(min_length=3)


class Outer(BaseModel):
    id: str
    count: int = Field(ge=2)
    ratio: float
    flag: bool
    inner: Inner
    items: list[Inner] = Field(min_length=2)
    maybe: str | None
    mapping: dict[str, int]
    optional_with_default: int = 7


def test_stub_from_schema_satisfies_pydantic_models() -> None:
    schema = Outer.model_json_schema()
    stub = stub_from_schema(schema)
    jsonschema.validate(stub, schema)
    obj = Outer.model_validate(stub)
    assert obj.count == 2 and obj.inner.kind == "alpha" and obj.inner.weight > 0 and len(obj.inner.label) == 3
    assert len(obj.items) == 2 and obj.flag is False and obj.id == ""
    assert "optional_with_default" not in stub  # only required fields are emitted


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "minLength": 4},
        {"type": "string", "format": "date-time"},
        {"type": "integer", "minimum": 3, "maximum": 9},
        {"type": "integer", "exclusiveMinimum": 3},
        {"type": "number", "exclusiveMinimum": 0},
        {"type": "number", "maximum": -2},
        {"type": "integer", "minimum": 1, "multipleOf": 5},
        {"type": ["null", "integer"], "minimum": 1},
        {"enum": ["x", "y"]},
        {"const": 42},
        {"type": "array", "items": {"type": "boolean"}, "minItems": 3},
        {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "minItems": 2},
        {"type": "object", "minProperties": 1, "properties": {"a": {"type": "integer"}}},
        {"allOf": [{"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}},
                   {"required": ["b"], "properties": {"b": {"type": "integer", "minimum": 5}}}]},
        {"oneOf": [{"type": "null"}, {"type": "object", "required": ["k"], "properties": {"k": {"const": "v"}}}]},
        {"$defs": {"N": {"type": "object", "required": ["v"], "properties": {"v": {"type": "integer", "minimum": 1}}}},
         "type": "object", "required": ["n"], "properties": {"n": {"$ref": "#/$defs/N"}}},
        {"$defs": {"T": {"type": "object", "required": ["name"],
                         "properties": {"name": {"type": "string"},
                                        "kids": {"type": "array", "items": {"$ref": "#/$defs/T"}}}}},
         "$ref": "#/$defs/T"},
        {},
    ],
)
def test_stub_from_schema_is_schema_valid(schema: dict[str, Any]) -> None:
    jsonschema.Draft202012Validator(schema).validate(stub_from_schema(schema))


# --------------------------------------------------------------------------- #
# LiteLLMProvider (litellm.acompletion monkeypatched; still offline)
# --------------------------------------------------------------------------- #


async def test_litellm_provider_request_shape_and_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    litellm = pytest.importorskip("litellm")
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return litellm.ModelResponse(
            model="some-local-model",
            choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"a": 1}'}}],
            usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setenv("MY_TEST_KEY", "sk-test-secret-value-123456")
    provider = LiteLLMProvider()
    rf = {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}, "strict": False}}
    result = await provider.chat(
        model="some-local-model",
        messages=USER,
        params={"temperature": 0.1, "max_tokens": 50, "timeout": 30, "api_base": "http://x", "api_key_env": "MY_TEST_KEY",
                "response_format": rf, "json_schema": {"type": "object"}, "schema_name": "r",
                "extra": {"reasoning_effort": "low"}},
    )
    assert result.text == '{"a": 1}' and result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 11 and result.usage.completion_tokens == 7
    assert result.usage.cost_usd == 0.0  # unknown model -> completion_cost fails -> 0.0
    assert captured["model"] == "some-local-model" and captured["api_key"] == "sk-test-secret-value-123456"
    assert captured["response_format"] == rf and captured["drop_params"] is True and captured["num_retries"] == 0
    assert captured["api_base"] == "http://x" and captured["reasoning_effort"] == "low" and captured["timeout"] == 30
    assert "json_schema" not in captured and "schema_name" not in captured and "api_key_env" not in captured

    with pytest.raises(LLMError, match="MISSING_KEY_VAR is not set"):
        await provider.chat(model="m", messages=USER, params={"api_key_env": "MISSING_KEY_VAR"})

    async def rate_limited(**kwargs: Any) -> Any:
        raise litellm.RateLimitError("429 for key sk-test-secret-value-123456", llm_provider="x", model="m")

    monkeypatch.setattr(litellm, "acompletion", rate_limited)
    with pytest.raises(TransientLLMError) as info:
        await provider.chat(model="m", messages=USER, params={"api_key_env": "MY_TEST_KEY"})
    assert "sk-test-secret-value-123456" not in str(info.value)

    async def unauthorized(**kwargs: Any) -> Any:
        raise litellm.AuthenticationError("bad key", llm_provider="x", model="m")

    monkeypatch.setattr(litellm, "acompletion", unauthorized)
    with pytest.raises(LLMError) as info2:
        await provider.chat(model="m", messages=USER, params={})
    assert not isinstance(info2.value, TransientLLMError)

    assert provider.supports_json_schema("ollama_chat/anything") is True
    assert provider.supports_json_schema("definitely/not-a-real-model") is False


def test_transient_classification_of_litellm_exceptions() -> None:
    litellm = pytest.importorskip("litellm")
    kw = {"llm_provider": "x", "model": "m"}
    transient = [
        litellm.RateLimitError("x", **kw),
        litellm.Timeout("x", **kw),
        litellm.APIConnectionError("x", **kw),
        litellm.InternalServerError("x", **kw),
        litellm.ServiceUnavailableError("x", **kw),
    ]
    permanent = [
        litellm.AuthenticationError("x", **kw),
        litellm.BadRequestError("x", **kw),
        litellm.ContextWindowExceededError("x", **kw),
        litellm.NotFoundError("x", **kw),
        ValueError("x"),
        BudgetExceeded("cost_usd", 2, 1),
    ]
    assert all(llm_mod.is_transient_error(e) for e in transient)
    assert not any(llm_mod.is_transient_error(e) for e in permanent)
