"""Regenerate the sample dataset and runs in examples/data.

The corpus is a made-up help centre for a note-taking app called "Nimbus Notes".
Two runs simulate a baseline RAG system and an improved one (better retrieval,
stricter answer prompt). Failures are planted on purpose so the reports have
something to find:

baseline: an invented number (q07), a flipped fact (q05), a retrieval miss that
leads to a made-up attachment limit (q06), and a faithful but off-topic answer (q09).
improved: fixes those, but ranks the right passage lower on q10 (a regression).

Run from the repository root:  python examples/build_sample_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

CORPUS = {
    "billing#0": "Nimbus Notes Pro costs 6 dollars per month or 60 dollars per year. Annual plans can be refunded within 14 days of purchase.",
    "billing#1": "To cancel a subscription, open Settings, choose Billing, and select Cancel plan. Your notes stay available in read-only mode after the plan ends.",
    "sync#0": "Notes sync automatically across devices when you are signed in. Sync pauses while a device is offline and resumes once it reconnects.",
    "sync#1": "If a note has a sync conflict, Nimbus keeps both versions and labels the newer one with the device name.",
    "security#0": "Two-step verification can be turned on under Settings, Security. Nimbus supports authenticator apps and hardware security keys.",
    "security#1": "End-to-end encryption is available for notebooks marked as private vaults. Lost vault passwords cannot be recovered by support.",
    "export#0": "You can export any notebook as Markdown, PDF, or HTML from the notebook menu. Exports include attachments up to 25 megabytes each.",
    "export#1": "Bulk export of every notebook at once is available in the web app under Settings, Data.",
    "sharing#0": "Shared notebooks can give people view or edit access. Owners can revoke access at any time from the Share dialog.",
    "sharing#1": "Free accounts can share up to 3 notebooks. Pro accounts have no sharing limit.",
    "storage#0": "Free accounts include 2 gigabytes of storage. Pro accounts include 100 gigabytes.",
    "offline#0": "Offline mode lets you edit notes with no connection in the mobile and desktop apps. The web app requires a connection.",
}

DATASET = [
    ("q01", "Can I get a refund on an annual Nimbus Notes plan?", {"billing#0": 2},
     "Yes. Annual plans can be refunded within 14 days of purchase."),
    ("q02", "How do I cancel my subscription, and what happens to my notes?", {"billing#1": 2},
     "Open Settings, choose Billing and select Cancel plan. Your notes stay available in read-only mode."),
    ("q03", "What happens when a note has a sync conflict?", {"sync#1": 2, "sync#0": 1},
     "Nimbus keeps both versions and labels the newer one with the device name."),
    ("q04", "How do I turn on two-step verification?", {"security#0": 2},
     "Turn it on under Settings, Security. Authenticator apps and hardware security keys are supported."),
    ("q05", "Can support recover a lost vault password?", {"security#1": 2},
     "No. Lost vault passwords cannot be recovered by support."),
    ("q06", "Which formats can I export a notebook to, and how big can attachments be?", {"export#0": 2, "export#1": 1},
     "Markdown, PDF or HTML, and exports include attachments up to 25 megabytes each."),
    ("q07", "How many notebooks can a free account share?", {"sharing#1": 2, "sharing#0": 1},
     "Free accounts can share up to 3 notebooks."),
    ("q08", "How much storage does a Pro account include?", {"storage#0": 2},
     "Pro accounts include 100 gigabytes of storage."),
    ("q09", "Can I edit notes offline in the web app?", {"offline#0": 2, "sync#0": 1},
     "No. The web app requires a connection; offline editing works in the mobile and desktop apps."),
    ("q10", "How do I remove someone's access to a shared notebook?", {"sharing#0": 2},
     "Owners can revoke access at any time from the Share dialog."),
]

BASELINE = {
    "q01": (["billing#0", "billing#1", "storage#0", "sharing#1", "export#0"],
            "Yes. Annual plans can be refunded within 14 days of purchase. [billing#0]"),
    "q02": (["billing#0", "billing#1", "storage#0", "sync#0", "security#0"],
            "Open Settings, choose Billing, and select Cancel plan. Your notes stay available in read-only mode after the plan ends. [billing#1]"),
    "q03": (["sync#0", "offline#0", "sync#1", "export#1", "billing#1"],
            "Nimbus keeps both versions of the note and labels the newer one with the device name. [sync#1]"),
    "q04": (["security#0", "security#1", "billing#1", "export#1", "sync#0"],
            "Turn on two-step verification under Settings, Security. Nimbus supports authenticator apps and hardware security keys. [security#0]"),
    "q05": (["security#1", "security#0", "billing#1", "sync#0", "storage#0"],
            "Yes. Support can reset a lost vault password after you verify your email. [security#1]"),
    "q06": (["storage#0", "sharing#0", "offline#0", "export#1", "billing#1"],
            "You can export notebooks as Markdown or Word files. Attachments up to 50 megabytes are included."),
    "q07": (["sharing#0", "sharing#1", "storage#0", "billing#0", "export#0"],
            "Free accounts can share up to 5 notebooks. [sharing#1]"),
    "q08": (["storage#0", "billing#0", "sharing#1", "export#0", "sync#0"],
            "Pro accounts include 100 gigabytes of storage. [storage#0]"),
    "q09": (["sync#0", "offline#0", "sync#1", "billing#1", "export#1"],
            "Notes sync automatically across devices when you are signed in. [sync#0]"),
    "q10": (["sharing#0", "sharing#1", "security#0", "billing#1", "export#1"],
            "Owners can revoke access at any time from the Share dialog. [sharing#0]"),
}

IMPROVED = {
    "q01": BASELINE["q01"],
    "q02": (["billing#1", "billing#0", "storage#0", "sync#0", "security#0"], BASELINE["q02"][1]),
    "q03": (["sync#1", "sync#0", "offline#0", "export#1", "billing#1"], BASELINE["q03"][1]),
    "q04": BASELINE["q04"],
    "q05": (["security#1", "security#0", "billing#1", "sync#0", "storage#0"],
            "No. Lost vault passwords cannot be recovered by support. [security#1]"),
    "q06": (["export#0", "export#1", "storage#0", "sharing#0", "offline#0"],
            "You can export any notebook as Markdown, PDF, or HTML from the notebook menu. Exports include attachments up to 25 megabytes each. [export#0]"),
    "q07": (["sharing#1", "sharing#0", "storage#0", "billing#0", "export#0"],
            "Free accounts can share up to 3 notebooks. [sharing#1]"),
    "q08": BASELINE["q08"],
    "q09": (["offline#0", "sync#0", "sync#1", "billing#1", "export#1"],
            "No. The web app requires a connection. Offline editing works in the mobile and desktop apps. [offline#0]"),
    "q10": (["sharing#1", "billing#1", "sharing#0", "security#0", "export#1"],
            "Owners can revoke access at any time from the Share dialog. [sharing#0]"),
}

CONTEXT_DEPTH = 3  # the generator sees the top 3 passages


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def run_rows(run: dict) -> list[dict]:
    rows = []
    for qid, (retrieved, answer) in run.items():
        contexts = [{"id": d, "text": CORPUS[d]} for d in retrieved[:CONTEXT_DEPTH]]
        rows.append({"id": qid, "retrieved": retrieved, "contexts": contexts, "answer": answer})
    return rows


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    write_jsonl(DATA / "corpus.jsonl", [{"id": k, "text": v} for k, v in CORPUS.items()])
    write_jsonl(DATA / "dataset.jsonl", [
        {"id": i, "question": q, "relevance": rel, "reference_answer": ref}
        for i, q, rel, ref in DATASET
    ])
    write_jsonl(DATA / "run_baseline.jsonl", run_rows(BASELINE))
    write_jsonl(DATA / "run_improved.jsonl", run_rows(IMPROVED))
    print(f"wrote sample data to {DATA}")


if __name__ == "__main__":
    main()
