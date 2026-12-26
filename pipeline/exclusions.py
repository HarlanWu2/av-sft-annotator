"""Shared question filter for drafts, retries, and previously exported records."""

import re

# Keep simultaneous audio/visual cues and spatial phrases such as "next to".
# Exclude ambiguous ordinal references as well as explicit sequencing.
_ORDER = re.compile(
    r"\b(?:before|after|first|second|third|last|final|finally|initial|initially|"
    r"next(?!\s+to\b)|then|previous(?:ly)?|earlier|later|early|late|immediately|"
    r"subsequent(?:ly)?|eventually|preced(?:e[ds]?|ing)|follow(?:s|ed|ing)?|"
    r"midway|halfway|mid[- ](?:video|clip|scene|recording)|over (?:time|seconds)|"
    r"middle (?:of (?:the )?)?(?:audio|clip|video|scene|recording)|"
    r"scene (?:sometimes )?(?:changes?|shifts?)|transition(?:s|ed)?|"
    r"start(?:s|ed|ing)?|begin(?:s|ning)?|began|end(?:s|ed|ing)?|"
    r"conclud(?:e[ds]?|ing)|at (?:the )?outset|in (?:what|which) order|"
    r"(?:opening|closing) (?:scene|shot|frame|part|moments?|seconds?|sequence|sound|action)|"
    r"(?:clip|video|recording|scene) (?:opens?|closes?|finishes?)|"
    r"(?:opens?|closes?|finishes?) (?:the )?(?:clip|video|recording|scene))\b|^When\b",
    re.I,
)


def excluded_question(question):
    return bool(_ORDER.search(question))
