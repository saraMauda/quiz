import json
import os
import sys
import time

import anthropic

SYSTEM_PROMPT = """You are a customer service triage assistant.
Given a customer inquiry, return ONLY a valid JSON object with these fields:
{
  "summary": "1-2 sentence summary",
  "category": "one of: billing / technical / logistics / returns / general",
  "requires_human": true or false,
  "human_reason": "short reason if requires_human is true, else null"
}
Do not include any text outside the JSON."""

MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 500

CRITICAL_KEYWORDS = ["urgent", "emergency", "critical", "immediately", "asap", "דחוף", "חירום"]
HIGH_KEYWORDS = ["broken", "not working", "nothing is working", "failed", "error", "wrong charge", "לא עובד", "שגיאה", "פגום"]
MEDIUM_KEYWORDS = ["problem", "issue", "delay", "בעיה", "עיכוב"]

CATEGORY_TO_TEAM = {
    "billing": "צוות חיוב וגבייה",
    "technical": "צוות תמיכה טכנית",
    "logistics": "צוות לוגיסטיקה ומשלוחים",
    "returns": "צוות החזרות",
    "general": "צוות שירות כללי",
}

# Business rules: financial / sensitive cases always require a human agent.
REFUND_KEYWORDS = ["refund", "charged twice", "double charge", "החזר", "חויבתי פעמיים", "חיוב כפול"]


def _load_dotenv() -> None:
    """Load variables from .env in the project directory (stdlib only)."""
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def _get_api_key() -> str:
    _load_dotenv()
    raw = os.environ.get("ANTHROPIC_API_KEY")
    return raw.strip() if raw else ""


def determine_urgency(text: str) -> str:
    """Rules engine: keyword-based urgency classification (no AI)."""
    lower = text.lower()
    for keyword in CRITICAL_KEYWORDS:
        if keyword in lower or keyword in text:
            return "critical"
    for keyword in HIGH_KEYWORDS:
        if keyword in lower or keyword in text:
            return "high"
    for keyword in MEDIUM_KEYWORDS:
        if keyword in lower or keyword in text:
            return "medium"
    return "low"


def map_category_to_team(category: str) -> str:
    return CATEGORY_TO_TEAM.get(category, CATEGORY_TO_TEAM["general"])


def apply_business_rules(ai_result: dict, inquiry: str, urgency: str) -> dict:
    """Overlay deterministic rules on top of AI output."""
    result = dict(ai_result)
    category = result.get("category", "general")
    result["team"] = map_category_to_team(category)

    lower = inquiry.lower()
    for keyword in REFUND_KEYWORDS:
        if keyword in lower or keyword in inquiry:
            result["requires_human"] = True
            result["human_reason"] = result.get("human_reason") or "פנייה כספית — נדרש אישור נציג"
            break

    if urgency == "critical" and not result.get("requires_human"):
        result["requires_human"] = True
        result["human_reason"] = "דחיפות קריטית — העברה לנציג"

    return result


def process_inquiry_with_ai(client: anthropic.Anthropic, inquiry: str) -> dict:
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": inquiry}],
    )
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        first_newline = raw.find("\n")
        raw = raw[first_newline + 1 :] if first_newline != -1 else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3].strip()
    return json.loads(raw)


def _truncate_input(text: str, max_len: int = 40) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _format_human_line(ai_result: dict) -> str:
    if ai_result.get("requires_human"):
        return f"Yes — {ai_result.get('human_reason', '')}"
    return "No"


def _print_inquiry_result(index: int, inquiry: str, result: dict, urgency: str) -> None:
    print("=" * 60)
    print(f"Inquiry #{index}")
    print(f'Input: "{_truncate_input(inquiry)}"')
    print("-" * 60)
    print(f"Summary      : {result['summary']}")
    print(f"Category     : {result['category']}")
    print(f"Team         : {result['team']}  ← (from rules engine)")
    print(f"Urgency      : {urgency}  ← (from rules engine)")
    print(f"Human needed : {_format_human_line(result)}")
    print("=" * 60)
    print()


def _print_summary_table(
    total: int,
    urgency_counts: dict[str, int],
    category_counts: dict[str, int],
    human_count: int,
) -> None:
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total inquiries processed : {total}")
    print()
    print("Urgency breakdown:")
    for level in ("critical", "high", "medium", "low"):
        print(f"  {level:10s}: {urgency_counts.get(level, 0)}")
    print()
    print("Category breakdown:")
    if category_counts:
        for category, count in sorted(category_counts.items()):
            print(f"  {category:12s}: {count}")
    else:
        print("  (no successful AI classifications)")
    print()
    print(f"Requiring human intervention : {human_count}")
    print("=" * 60)


def run_pipeline(inquiries: list[str]) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    api_key = _get_api_key()
    if not api_key:
        print("Error: ANTHROPIC_API_KEY not found.")
        print()
        print("Place the .env file (sent by email) in the project folder.")
        print("It should contain: ANTHROPIC_API_KEY=your_key_here")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    urgency_counts: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    category_counts: dict[str, int] = {}
    human_count = 0

    for i, inquiry in enumerate(inquiries):
        urgency = determine_urgency(inquiry)
        urgency_counts[urgency] += 1

        try:
            ai_result = process_inquiry_with_ai(client, inquiry)
            result = apply_business_rules(ai_result, inquiry, urgency)
            _print_inquiry_result(i + 1, inquiry, result, urgency)

            category = result.get("category", "unknown")
            category_counts[category] = category_counts.get(category, 0) + 1
            if result.get("requires_human"):
                human_count += 1
        except Exception as error:
            print(f"⚠️  AI processing failed for inquiry #{i + 1}: {error}")
            print()

        if i < len(inquiries) - 1:
            time.sleep(0.5)

    _print_summary_table(len(inquiries), urgency_counts, category_counts, human_count)
