"""Public tests for the double ratchet session engine."""

from __future__ import annotations

import pytest

from engine.ratchet.state import (
    advance,
    message_key,
    ratchet_batch,
    skip_keys,
    take_skipped,
)


def _state(session_id: str = "alpha") -> dict:
    return {
        "session_id": session_id,
        "root_key": b"\x11" * 32,
        "chain_key": b"\x22" * 32,
        "counter": 0,
        "highest": 0,
        "skipped": {},
        "used": [],
        "max_skip": 64,
        "max_skip_age": 32,
    }


def test_advance_steps_ratchet() -> None:
    state = _state("alpha")
    root_before = state["root_key"]
    chain_before = state["chain_key"]

    summary = advance(state)

    assert state["counter"] == 1
    assert summary["counter"] == 1
    assert summary["root_key"] == state["root_key"]
    assert summary["chain_key"] == state["chain_key"]
    assert state["root_key"] != root_before
    assert state["chain_key"] != chain_before

    second = advance(state)

    assert second["counter"] == 2
    assert second["root_key"] != summary["root_key"]


def test_message_key_unique_per_counter() -> None:
    state = _state("alpha")
    first = message_key(state, 0)

    assert isinstance(first, bytes)
    assert len(first) == 32

    other = _state("alpha")
    second = message_key(other, 1)

    assert second != first

    with pytest.raises(ValueError):
        message_key(state, 0)


def test_skip_keys_recorded() -> None:
    state = _state("alpha")

    result = skip_keys(state, 3, {"max_skip": 8})

    assert result["skipped"] == 3
    assert result["counter"] == 3
    assert result["stored"] == [0, 1, 2]
    assert state["counter"] == 3
    assert sorted(state["skipped"]) == [0, 1, 2]
    for counter in (0, 1, 2):
        entry = state["skipped"][counter]
        assert isinstance(entry["key"], bytes)
        assert len(entry["key"]) == 32
    assert len({state["skipped"][counter]["key"] for counter in (0, 1, 2)}) == 3


def test_take_skipped_removes_key() -> None:
    state = _state("alpha")
    skip_keys(state, 2, {"max_skip": 8})
    stored = state["skipped"][0]["key"]

    taken = take_skipped(state, 0)

    assert taken == stored
    assert 0 not in state["skipped"]

    with pytest.raises(KeyError):
        take_skipped(state, 0)

    with pytest.raises(KeyError):
        take_skipped(state, 5)


def test_batch_sessions_independent() -> None:
    states = {"alpha": _state("alpha"), "beta": _state("beta")}
    advance(states["alpha"])
    advance(states["alpha"])

    outcome = ratchet_batch(states)

    assert outcome["count"] == 2
    assert outcome["sessions"]["alpha"]["counter"] == 3
    assert outcome["sessions"]["beta"]["counter"] == 1
    assert states["alpha"]["counter"] == 3
    assert states["beta"]["counter"] == 1
    assert states["alpha"]["root_key"] != states["beta"]["root_key"]