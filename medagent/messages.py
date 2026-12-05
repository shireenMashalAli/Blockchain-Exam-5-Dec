"""
messages.py - the structured JSON messages that agents exchange.

WHY MESSAGES
  Before this change one Python function handed DataFrames and dictionaries from step to step.
  Now every hand-over is an envelope like this:

    {"message_id": "MSG-...", "processing_id": "PROC-...", "sender": "nlp", "receiver": "feature_mapping",
     "message_type": "nlp.result", "created_at": "...", "schema_version": "1.0",
     "payload": {...}, "payload_sha256": "..."}

  The sender seals the payload with SHA-256 (INTEGRITY). The receiver checks the envelope, checks that the
  message is really addressed to it, recomputes the hash and validates the payload against its input
  schema before it does any work. A message that fails any check is rejected and reported to the
  orchestrator; it is never silently used.
"""
import math
import uuid

from jsonschema import Draft202012Validator

from medagent.utils import canonical_json, now, sha256

SCHEMA_VERSION = "1.0"

ENVELOPE_SCHEMA = {
    "type": "object",
    "required": ["message_id", "processing_id", "sender", "receiver", "message_type", "created_at",
                 "schema_version", "payload", "payload_sha256"],
    "additionalProperties": False,
    "properties": {
        "message_id": {"type": "string", "pattern": "^MSG-[0-9A-F]{16}$"},
        "processing_id": {"type": "string", "pattern": "^PROC-[0-9A-F]{12}$"},
        "sender": {"type": "string", "minLength": 1},
        "receiver": {"type": "string", "minLength": 1},
        "message_type": {"type": "string", "minLength": 1},
        "created_at": {"type": "string"},
        "schema_version": {"const": SCHEMA_VERSION},
        "payload": {"type": "object"},
        "payload_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
}
_ENVELOPE = Draft202012Validator(ENVELOPE_SCHEMA)


class MessageError(ValueError):
    """A message is malformed, addressed to someone else, altered after sealing, or breaks a schema."""


def json_safe(value):
    """Turn NaN into None and tuples into lists, so that every payload is strict JSON.

    Input: any JSON-like value. Output: the same value without NaN or infinity.
    Why: canonical_json must give the same text on both sides, and NaN is not valid JSON.
    """
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):       # numpy scalars
        return json_safe(value.item())
    return value


def payload_hash(payload):
    """SHA-256 of the canonical JSON text of a payload (same content -> same hash)."""
    return sha256(canonical_json(payload))


def make(processing_id, sender, receiver, message_type, payload):
    """Create and seal one message.

    Inputs: processing id of the request, sender and receiver agent names, a dotted message type and the payload.
    Output: the envelope dictionary. The payload is converted to strict JSON first and then hashed.
    """
    payload = json_safe(payload)
    return {"message_id": "MSG-" + uuid.uuid4().hex[:16].upper(), "processing_id": processing_id,
            "sender": sender, "receiver": receiver, "message_type": message_type, "created_at": now(),
            "schema_version": SCHEMA_VERSION, "payload": payload, "payload_sha256": payload_hash(payload)}


def errors(schema, data):
    """All validation errors of `data` against a JSON schema, as short readable strings."""
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message[:160]}"
            for e in Draft202012Validator(schema).iter_errors(data)]


def verify(message, receiver, payload_schema=None):
    """Check a received message before any work is done.

    Checks, in this order: envelope structure, correct receiver, unchanged payload (hash) and payload schema.
    Output: the payload. Error handling: raises MessageError with every problem found.
    """
    problems = [f"envelope {p}" for p in
                [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message[:160]}" for e in _ENVELOPE.iter_errors(message)]]
    if problems:
        raise MessageError("; ".join(problems))
    if message["receiver"] != receiver:
        raise MessageError(f"message {message['message_id']} is addressed to '{message['receiver']}', not to '{receiver}'")
    if payload_hash(message["payload"]) != message["payload_sha256"]:
        raise MessageError(f"payload of {message['message_id']} was changed after it was sealed (SHA-256 mismatch)")
    if payload_schema:
        found = errors(payload_schema, message["payload"])
        if found:
            raise MessageError(f"payload of {message['message_type']} breaks the schema of '{receiver}': " + "; ".join(found[:5]))
    return message["payload"]
