"""Part E1: Single-source extraction contract, prompt builder, strict parser, and validator."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "desc": "string (one sentence)"},
    "customer_name": {"type": "str_or_null", "desc": "string or null"},
    "product": {"type": "str_or_null", "desc": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "desc": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "desc": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "desc": "boolean"},
    "amount_inr": {
        "type": "number_or_null",
        "desc": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    """Strip exclamation marks and collapse repeated whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build extraction prompt from CONTRACT; MESSAGE: <text> is always the last line."""
    spec = {k: v["desc"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    """Strictly parse raw text as a JSON object; never repair malformed output."""
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def check(result):
    """Validate parsed dict against CONTRACT; return list of problem strings."""
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        val = result[key]
        t = spec["type"]
        if t == "str":
            if not isinstance(val, str):
                problems.append(f"{key} must be str")
        elif t == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key} must be str or null")
        elif t == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"{key} must be one of {spec['allowed']}")
        elif t == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key} must be bool")
        elif t == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"{key} must be number or null")
    return problems
