import ast
from pathlib import Path

base = Path(__file__).resolve().parent
t = ast.parse((base / "pilot.py").read_text())
items = {}
topics = []
for x in ast.walk(t):
    if isinstance(x, (ast.Assign, ast.AugAssign)):
        key = x.targets[0] if isinstance(x, ast.Assign) else x.target
        if not isinstance(key, ast.Name):
            continue
        if key.id == "TOPICS":
            topics.extend(ast.literal_eval(x.value))
        if key.id in ("VIS", "AUD", "P2", "SEM", "EVD", "instructions"):
            items[key.id] = ast.literal_eval(x.value)
assert len(topics) == 10
main = items["instructions"] % (
    "{topic}",
    "{visual_observations}",
    "{audio_observations}",
    "{source_hint}",
)
refill = ast.parse((base / "refill.py").read_text())
extra = next(
    n.value
    for n in ast.walk(refill)
    if isinstance(n, ast.Constant)
    and isinstance(n.value, str)
    and n.value.startswith("Write precise, simple quiz")
)
prompt = next(
    n
    for n in ast.walk(refill)
    if isinstance(n, ast.JoinedStr)
    and isinstance(n.values[0], ast.Constant)
    and n.values[0].value.startswith("Visual notes")
)
rf = "".join(
    n.value if isinstance(n, ast.Constant) else "{" + ast.unparse(n.value) + "}"
    for n in prompt.values
)
content = [
    "# Audio-visual SFT question templates",
    "The generator receives ten prompts in a batch. Each uses one topic and asks for three candidate pairs. Topics can overlap. The final target is an average of five accepted pairs per video. The 70/30 split applies to open-ended and multiple-choice records across the entire dataset. No fixed share is assigned to any topic or modality.",
    "## Main prompt",
    "```text\n" + main + "\n```",
    "## Topic substitutions",
    "\n".join(f"{i}. {topic}" for i, topic in enumerate(topics, 1)),
]
for title, body in [
    ("Video-only observations", items["VIS"]),
    ("Audio-only observations", items["AUD"]),
    ("Blind answer prompt", items["P2"] + "{numbered_questions}"),
    ("Agreement check", items["SEM"]),
    ("Evidence check", items["EVD"]),
    ("Additional questions when the pool falls short", extra + "\n\n" + rf),
]:
    content += ["## " + title, "```text\n" + body.strip() + "\n```"]
content += [
    "## Multiple-choice conversion",
    "Qwen drafts distractors for existing question-answer pairs. The two instructions request “different plausible but incorrect alternatives” and “incorrect short answers that are distinct and mutually exclusive”. Three filtered distractors and the original answer form four options. MiniCPM answers twice, first in the original order and then with the options rotated by two positions. Both predictions must map back to the answer.",
    "```text\n<video>\n{question}\nA. {option_a}\nB. {option_b}\nC. {option_c}\nD. {option_d}\nChoose one option. Answer with the letter and the full option text.\n```",
    "Prompt word counts guide generation. They are not strict length limits on exported records. Agreement is a consistency check and does not establish factual correctness.",
]
OUTPUT = base.parent / "docs"
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "prompts.md").write_text("\n\n".join(content) + "\n")
