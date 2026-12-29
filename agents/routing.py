import re

ROUTE_DIAGNOSTIC = "diagnostic"
ROUTE_KNOWLEDGE = "knowledge"
ROUTE_WORKFLOW = "workflow"
ROUTE_CLASSIFY = "classify"
ROUTE_GREETING = "greeting"

_CATEGORY_PATTERNS = (
    (re.compile(r"\b(?:laptop|battery|keyboard|screen|power)\b", re.I), "Laptop hardware support"),
    (re.compile(r"\bvpn\b", re.I), "VPN support"),
    (re.compile(r"\bwindows\b", re.I), "Windows support"),
    (re.compile(r"\boutlook\b", re.I), "Outlook support"),
    (re.compile(r"\b(?:network|wifi|wi-fi|internet|connectivity)\b", re.I), "Network connectivity support"),
    (re.compile(r"\b(?:password|mfa|multi.factor|otp)\b", re.I), "Password and MFA support"),
    (
        re.compile(r"\b(?:install\w*|software|application|app)\b", re.I),
        "Software installation support",
    ),
    (re.compile(r"\b(?:github|repository|repo)\b", re.I), "GitHub access support"),
    (re.compile(r"\b(?:incident|escalat)\w*\b", re.I), "IT incident escalation support"),
)
_SYMPTOM_PATTERN = re.compile(
    r"\b(?:fail(?:s|ed|ing)?|cannot|can't|unable|error|issue|problem|"
    r"time(?:s|d)?[ -]?out|timing out|not working|disconnect\w*|drop\w*|stuck|missing|crash\w*|"
    r"won't|doesn't|does not|isn't|is not|not sync\w*|"
    r"not synchroniz\w*)\b",
    re.IGNORECASE,
)
_DIAGNOSTIC_PATTERN = re.compile(
    r"\b(?:simulate|check|run)\b.*\b(?:vpn|outlook|network|service)\b|"
    r"\b(?:vpn|outlook|network)\s+(?:status|health)\b",
    re.IGNORECASE,
)
_KNOWLEDGE_PATTERN = re.compile(
    r"\b(?:policy|procedure|documented|instructions|how do i|how to|"
    r"how can i|what are|where can i|where do i|which steps|"
    r"knowledge base|install\w*|software catalog|managed software|"
    r"application catalog|app catalog)\b",
    re.IGNORECASE,
)
_GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening)"
    r"(?: there)?[.!?]*$",
    re.IGNORECASE,
)


def route_intent(text: str) -> str:
    """Choose a direct low-cost path only for clear requests."""
    if not isinstance(text, str) or not text.strip():
        return ROUTE_CLASSIFY
    if _GREETING_PATTERN.fullmatch(text.strip()):
        return ROUTE_GREETING
    if _SYMPTOM_PATTERN.search(text):
        return ROUTE_WORKFLOW
    if _DIAGNOSTIC_PATTERN.search(text):
        return ROUTE_DIAGNOSTIC
    if _KNOWLEDGE_PATTERN.search(text) and any(
        pattern.search(text) for pattern, _ in _CATEGORY_PATTERNS
    ):
        return ROUTE_KNOWLEDGE
    return ROUTE_CLASSIFY


def issue_memory_summary(text: str) -> str:
    """Map a request to a fixed, non-sensitive category instead of storing text."""
    for pattern, summary in _CATEGORY_PATTERNS:
        if pattern.search(text):
            return summary
    return "General IT support"
