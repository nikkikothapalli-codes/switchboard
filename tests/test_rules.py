from __future__ import annotations

import pytest
from pydantic import ValidationError

from switchboard.errors import ConfigError
from switchboard.router.rules import MatchSpec, Policy, load_policy
from switchboard.schemas import ChatRequest

from .conftest import ask, make_policy


def test_model_glob_matches():
    spec = MatchSpec(model=["gpt-4*", "claude-*"])
    assert spec.matches(ask("hi", model="gpt-4o"), key_tags=[], headers={})
    assert spec.matches(ask("hi", model="claude-3-5-sonnet"), key_tags=[], headers={})
    assert not spec.matches(ask("hi", model="llama3"), key_tags=[], headers={})


def test_key_tag_matching_is_any_of():
    spec = MatchSpec(key_tags=["batch", "internal"])
    assert spec.matches(ask("hi"), key_tags=["internal"], headers={})
    assert not spec.matches(ask("hi"), key_tags=["production"], headers={})


def test_prompt_size_bounds():
    spec = MatchSpec(max_prompt_tokens=10)
    assert spec.matches(ask("short"), key_tags=[], headers={})
    assert not spec.matches(ask("word " * 200), key_tags=[], headers={})

    lower = MatchSpec(min_prompt_tokens=50)
    assert lower.matches(ask("word " * 200), key_tags=[], headers={})
    assert not lower.matches(ask("short"), key_tags=[], headers={})


def test_header_matching_is_case_insensitive_on_name():
    spec = MatchSpec(header={"X-Tenant": "acme"})
    assert spec.matches(ask("hi"), key_tags=[], headers={"x-tenant": "acme"})
    assert not spec.matches(ask("hi"), key_tags=[], headers={"x-tenant": "other"})
    assert not spec.matches(ask("hi"), key_tags=[], headers={})


def test_first_match_wins(policy):
    premium = policy.select(ask("hi", model="gpt-4o"), key_tags=[], headers={})
    default = policy.select(ask("hi", model="llama3"), key_tags=[], headers={})
    assert premium is not None and premium.name == "premium"
    assert default is not None and default.name == "default"


def test_catch_all_absent_means_no_route():
    policy = make_policy(
        routes=[{"name": "only-gpt", "match": {"model": "gpt-*"}, "targets": ["primary"]}]
    )
    assert policy.select(ask("hi", model="llama3"), key_tags=[], headers={}) is None


def test_unknown_target_is_rejected():
    with pytest.raises(ValidationError, match="unknown provider"):
        make_policy(routes=[{"name": "bad", "targets": ["nope"]}])


def test_duplicate_provider_names_rejected():
    with pytest.raises(ValidationError, match="unique"):
        Policy.model_validate(
            {
                "providers": [
                    {"name": "a", "type": "mock", "model": "m"},
                    {"name": "a", "type": "mock", "model": "m"},
                ],
                "routes": [{"name": "r", "targets": ["a"]}],
            }
        )


def test_shipped_policies_are_valid():
    for path in ("routing.yaml", "routing.demo.yaml"):
        policy = load_policy(path)
        assert policy.routes and policy.providers


def test_missing_policy_file_raises_config_error():
    with pytest.raises(ConfigError, match="not found"):
        load_policy("does-not-exist.yaml")


def test_stream_flag_is_matchable():
    spec = MatchSpec(stream=True)
    streaming = ChatRequest(model="m", messages=[{"role": "user", "content": "x"}], stream=True)
    assert spec.matches(streaming, key_tags=[], headers={})
    assert not spec.matches(ask("x"), key_tags=[], headers={})
