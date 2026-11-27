"""Double ratchet session state helpers.

A session state is a plain dictionary:

    session_id   str    identifier of the conversation
    root_key     bytes  32 byte root key
    chain_key    bytes  32 byte chain key
    counter      int    number of message keys already consumed
    highest      int    highest counter this session ever reached
    skipped      dict   counter -> {"key": bytes, "stored_at": int}
    used         list   counters whose message key was already handed out
    max_skip     int    maximum number of skipped keys kept at once
    max_skip_age int    number of ratchet steps a skipped key stays usable

Key material is produced with hmac and hashlib only; the module never reads
the clock, the network or any entropy source, so every result is reproducible.
"""

from __future__ import annotations

import hashlib
import hmac

MAX_SKIP = 64
MAX_SKIP_AGE = 32
KEY_SIZE = 32


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _counter_bytes(counter: int) -> bytes:
    return int(counter).to_bytes(8, "big", signed=False)


def _is_counter(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _message_key_from(root_key: bytes, chain_key: bytes, counter: int) -> bytes:
    # The counter is part of the keyed input, so every message step yields a
    # distinct message key even though root and chain key may be unchanged.
    return _hmac(root_key, b"/message" + chain_key + _counter_bytes(counter))


def _expire_skipped(state: dict) -> None:
    """Drop skipped entries that outlived the age limit.

    The age of an entry is the number of ratchet steps taken since it was
    stored (``stored_at`` records the session position at storage time), so a
    jump that moves the counter over the entry does not age it.
    """
    age_limit = state.get("max_skip_age", MAX_SKIP_AGE)
    current = state.get("counter", 0)
    expired = [
        counter
        for counter, entry in state["skipped"].items()
        if current - entry.get("stored_at", current) > age_limit
    ]
    for counter in expired:
        del state["skipped"][counter]


def advance(state: dict) -> dict:
    """Advance the ratchet by one message step.

    The counter moves forward by exactly one. The chain key is replaced by an
    hmac of the previous chain key and the new counter, then the root key is
    replaced by an hmac of the previous root key over the new chain key. Both
    replacements are one way, so a session key leaked after a step cannot
    recover message keys used before that step. Skipped keys that stayed in
    the store longer than the age limit are dropped.

    Returns a dictionary with counter, root_key, chain_key and skipped.
    """
    counter = state["counter"] + 1
    chain_key = _hmac(state["chain_key"], b"/chain" + _counter_bytes(counter))
    root_key = _hmac(state["root_key"], b"/root" + chain_key)
    state["chain_key"] = chain_key
    state["root_key"] = root_key
    state["counter"] = counter
    if counter > state.get("highest", 0):
        state["highest"] = counter
    _expire_skipped(state)
    return {
        "counter": counter,
        "root_key": root_key,
        "chain_key": chain_key,
        "skipped": len(state["skipped"]),
    }


def message_key(state: dict, counter: int) -> bytes:
    """Return the single use message key for counter.

    A key that was skipped earlier is served from the skipped store and the
    entry is removed in the same call, so a late message still decrypts. A
    key that was already handed out is refused, so one message key never
    protects two messages. A counter behind the current one without a stored
    key raises ValueError because its key is gone for good.
    """
    if not _is_counter(counter):
        raise ValueError("counter must be a non negative integer")
    _expire_skipped(state)
    # Out of order delivery: the key for this counter was stored when the
    # session jumped over it. Consume the stored entry, exactly once.
    if counter in state["skipped"]:
        entry = state["skipped"].pop(counter)
        state.setdefault("used", []).append(counter)
        return entry["key"]
    if counter < state["counter"]:
        raise ValueError("counter already passed")
    used = state.setdefault("used", [])
    if counter in used:
        raise ValueError("message key already handed out")
    key = _message_key_from(state["root_key"], state["chain_key"], counter)
    used.append(counter)
    return key


def skip_keys(state: dict, until: int, policy: dict | None = None) -> dict:
    """Store every message key between the current counter and until.

    The jump is bounded: a request that would skip more keys than the policy
    allows is refused with ValueError and leaves the state untouched. Each
    stored key remembers the step at which it was stored so that it can
    expire after the age limit.

    Returns a dictionary with skipped, stored and counter.
    """
    if not _is_counter(until):
        raise ValueError("until must be a non negative integer")
    if until < state["counter"]:
        raise ValueError("until must not move the counter backwards")
    policy = policy or {}
    max_skip = policy.get("max_skip", state.get("max_skip", MAX_SKIP))
    start = state["counter"]
    jump = until - start
    if jump > max_skip:
        raise ValueError(f"skip limit exceeded: {jump}>{max_skip}")
    chain_key = state["chain_key"]
    root_key = state["root_key"]
    stored: list[int] = []
    pending: dict[int, dict] = {}
    for counter in range(start, until):
        key = _message_key_from(root_key, chain_key, counter)
        # The entry is born at the session position reached by the jump, so
        # its age only counts ratchet steps taken after it was stored.
        pending[counter] = {"key": key, "stored_at": until}
        stored.append(counter)
        # Mirror advance() at step counter+1: both keys derive with the same
        # new counter, so a jump reproduces exactly the state of stepping
        # through the same range one message at a time.
        step = counter + 1
        chain_key = _hmac(chain_key, b"/chain" + _counter_bytes(step))
        root_key = _hmac(root_key, b"/root" + chain_key)
    state["skipped"].update(pending)
    state["chain_key"] = chain_key
    state["root_key"] = root_key
    state["counter"] = until
    if until > state.get("highest", 0):
        state["highest"] = until
    return {"skipped": jump, "stored": stored, "counter": until}


def store_skipped(state: dict, keys: dict) -> dict:
    """Store message keys that belong to counters skipped earlier.

    Every counter must be new. A counter that is already stored and a key
    that is byte identical to a stored key are refused with ValueError, so a
    message key is never registered twice.

    Returns a dictionary with stored and count.
    """
    if not isinstance(keys, dict):
        raise TypeError("keys must be a mapping of counter to key")
    known = {entry.get("key") for entry in state["skipped"].values()}
    pending: dict[int, dict] = {}
    stored: list[int] = []
    for counter, key in keys.items():
        if not _is_counter(counter):
            raise ValueError("counter must be a non negative integer")
        if not isinstance(key, (bytes, bytearray)) or len(key) != KEY_SIZE:
            raise ValueError("message key must be 32 bytes")
        key_bytes = bytes(key)
        if counter in state["skipped"] or counter in pending:
            raise ValueError("duplicate counter")
        if key_bytes in known:
            raise ValueError("duplicate message key")
        pending[counter] = {"key": key_bytes, "stored_at": state["counter"]}
        known.add(key_bytes)
        stored.append(counter)
    state["skipped"].update(pending)
    return {"stored": stored, "count": len(stored)}


def take_skipped(state: dict, counter: int) -> bytes:
    """Take a skipped message key out of the store and remove it.

    Taking is one shot: the entry is deleted before it is returned, so a
    replay of the same counter fails with KeyError. An entry that stayed in
    the store longer than the age limit is expired, is dropped and also
    fails with KeyError.

    Returns the 32 byte message key, or raises KeyError.
    """
    if not _is_counter(counter):
        raise ValueError("counter must be a non negative integer")
    _expire_skipped(state)
    entry = state["skipped"].pop(counter, None)
    if entry is None:
        raise KeyError(counter)
    state.setdefault("used", []).append(counter)
    return entry["key"]


def check_counter(state: dict, counter: int) -> bool:
    """Report whether counter may be accepted as a forward counter.

    Only whole, non negative counters at or ahead of the current counter are
    accepted, and the jump may not be larger than the skip limit. A counter
    behind the current one is a rollback and is refused.
    """
    if not _is_counter(counter) or counter < 0:
        return False
    if counter < state["counter"]:
        return False
    max_skip = state.get("max_skip", MAX_SKIP)
    if counter - state["counter"] > max_skip:
        return False
    return True


def validate_state(state: dict) -> list[str]:
    """Return the list of problems found in state, empty when it is healthy.

    The checks cover a counter that moved backwards, a skipped store larger
    than the limit and message keys that repeat inside the skipped store.
    """
    problems: list[str] = []
    counter = state.get("counter")
    if not _is_counter(counter):
        problems.append("counter_invalid")
    else:
        highest = state.get("highest")
        if _is_counter(highest) and counter < highest:
            problems.append(f"counter_rollback:{counter}<{highest}")
    skipped = state.get("skipped", {})
    max_skip = state.get("max_skip", MAX_SKIP)
    if len(skipped) > max_skip:
        problems.append(f"skipped_over_limit:{len(skipped)}>{max_skip}")
    seen: dict[bytes, int] = {}
    for counter_key in sorted(skipped):
        material = skipped[counter_key].get("key")
        if material in seen:
            problems.append(f"duplicate_key:{seen[material]},{counter_key}")
        else:
            seen[material] = counter_key
    return problems


def ratchet_batch(sessions: dict) -> dict:
    """Advance every session exactly once, keeping sessions independent.

    Each state is advanced on its own, so a batch never borrows the counter,
    the chain key or the root key of another session.

    Returns a dictionary with sessions, count and advanced.
    """
    results: dict[str, dict] = {}
    for session_id, session_state in sessions.items():
        results[session_id] = advance(session_state)
    return {"sessions": results, "count": len(results), "advanced": len(results)}
