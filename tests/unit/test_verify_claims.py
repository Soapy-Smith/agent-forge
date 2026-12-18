"""Direct, table-driven tests of the verified_brief gate (evals/verify_claims.py).

Three groups:

* BYPASSES   - every way review B got a bad artifact accepted (ids E*, D*, X* as in
               docs/reviews/review_b_verified_brief_pack.md). Each must now be rejected with a
               specific defect code.
* DEFECTS    - at least one case per defect code, isolating the check that emits it.
* REGRESSIONS- the attacks that never worked must keep failing, and honest outputs must pass.

The gate is called exactly as runtime/loop.py calls it: a PreStop HookContext whose ``extra``
carries ``corpus_dir``, ``run_inputs`` and the pinned ``upstream`` outputs. The baseline
artifacts come from one real engine run with the offline mock.

Set AGENT_FORGE_TEST_PACK to run these tests against a copy of the pack (mutation testing).
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent_forge.engine import resolve_workflow_dir, run_workflow
from agent_forge.runtime.contracts import load_contract, resolve_callable
from agent_forge.runtime.types import HookContext, HookEvent

PACK = Path(os.environ.get("AGENT_FORGE_TEST_PACK") or resolve_workflow_dir("verified_brief"))
CORPUS = PACK / "corpus"
Q = "What was Northwind Robotics revenue in FY2025?"
Q_NONE = "What is the patent litigation exposure in Brazil?"
AUDIENCE = "an investment committee"
ARTIFACTS = {"discover": {"evidence": "evidence/discover.json"}, "challenge": {"evidence": "evidence/challenge.json"},
             "synthesize": {"brief": "brief.md", "evidence": "evidence.json"}}
GATE = resolve_callable("evals/verify_claims.py:gate", PACK)
G = sys.modules[GATE.__module__]
R = G.R


def _config(node: str) -> dict:
    specs = load_contract(PACK).gates[HookEvent.PRE_STOP]
    spec = next(s for s in specs if s.type == "python" and (s.matcher is None or __import__("re").search(s.matcher, node)))
    return dict(spec.config)


# --------------------------------------------------------------------------- #
# baseline: one real run per question
# --------------------------------------------------------------------------- #


def _run(root: Path, question: str) -> dict:
    r = asyncio.run(run_workflow(PACK, {"question": question}, runs_root=root, run_id="r"))
    assert r.status == "ACCEPTED", (r.reason, r.nodes)
    outs = {n: json.loads((r.run_dir / f"nodes/{n}.json").read_text()) for n in ARTIFACTS}
    outs = {k: (v["output"] if isinstance(v, dict) and "output" in v and "claims" not in v else v) for k, v in outs.items()}
    return {"ws": r.run_dir / "workspace", "outs": outs, "question": question}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("base"), Q)


@pytest.fixture(scope="module")
def base_none(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("base_none"), Q_NONE)


class Case:
    """A mutable copy of a baseline: workspace, the three node outputs, the pinned gate context."""

    def __init__(self, base: dict, tmp_path: Path):
        self.ws = tmp_path / "ws"
        shutil.copytree(base["ws"], self.ws, ignore=shutil.ignore_patterns(".git", "rejected"))
        self.outs = copy.deepcopy(base["outs"])
        self.question = base["question"]
        self.inputs = {"question": self.question, "audience": AUDIENCE, "max_claims": 6}
        self.upstream = {b: copy.deepcopy(self.outs[b]) for b in ("discover", "challenge")}
        self.corpus = CORPUS
        self.pinned = True
        self.config: dict = {}

    # -- writers: what the honest workers write for a given output ---------- #
    def write_packet(self, node: str) -> None:
        (self.ws / f"evidence/{node}.json").write_text(json.dumps(self.outs[node], indent=2, ensure_ascii=False) + "\n")

    def write_draft(self) -> None:
        out = self.outs["synthesize"]
        (self.ws / "brief.md").write_text(str(out.get("body_markdown") or ""))
        gaps = R.merge_packets(self.upstream)[2]
        rec = R.evidence_record(self.question, AUDIENCE, out, gaps)
        (self.ws / "evidence.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")

    def rerender(self) -> None:
        """Recompute caveats and body for the current title/claims/sources, as the synthesize worker does."""
        out = self.outs["synthesize"]
        gaps = R.merge_packets(self.upstream)[2]
        out["caveats"] = R.expected_caveats(self.question, out["claims"], out["sources"], gaps)
        out["body_markdown"] = R.render_brief(out["title"], self.question, AUDIENCE, out["claims"], out["sources"], out["caveats"])

    def gate(self, node: str):
        extra = {"corpus_dir": str(self.corpus)}
        if self.pinned:
            extra["run_inputs"] = dict(self.inputs)
            extra["upstream"] = copy.deepcopy(self.upstream) if node == "synthesize" else {}
        ctx = HookContext(event=HookEvent.PRE_STOP, run_id="t", node_id=node, attempt=1, workspace=str(self.ws),
                          workflow_dir=str(PACK), output=self.outs[node], artifacts=dict(ARTIFACTS[node]), extra=extra)
        return GATE(ctx, {**_config(node), **self.config})


def codes(verdict) -> set[str]:
    return {d.code for d in verdict.defects if d.severity.value == "error"}


def src(sid: str, rel: str, excerpt: str, title: str | None = None) -> dict:
    """A source that is genuinely in the bundled corpus (right title, right hash)."""
    data = (CORPUS / rel).read_bytes()
    return {"id": sid, "title": title if title is not None else R.doc_title(data.decode(), Path(rel).stem),
            "url": f"corpus:{rel}", "excerpt": excerpt, "retrieved_at": R.file_hash(data)}


def claim(cid: str, quote: str, text: str | None = None, sources=("S1",), stance: str = "supports") -> dict:
    return {"id": cid, "text": quote if text is None else text, "source_ids": list(sources), "quote": quote,
            "stance": stance, "confidence": 0.9}


PRESS = "02_fy2025_press_release.md"
AUDIT = "03_auditor_memo.md"
BOARD = "10_board_minutes_excerpt.md"
S_PRESS = "Northwind Robotics reported FY2025 revenue of $48.2 million."
S_AUDIT = "The auditor's restated FY2025 revenue for Northwind Robotics is $41.7 million."
S_OVER = "The auditor concluded that the reported FY2025 revenue figure was overstated."
P_PRESS = ("Northwind Robotics reported FY2025 revenue of $48.2 million. That is an increase of 55% over the prior year. "
           "Management described the year as the strongest in company history.")
P_AUDIT3 = "No adjustment was proposed to gross margin percentages, which the auditor has not yet finished testing."
P_BOARD = ("The chief financial officer stated that the FY2025 revenue figure in the press release was preliminary and "
           "unaudited. The board has not yet approved a corrected announcement.")
GAP_OK = "The retrieved sources contain no statement that addresses the question: " + Q


def one_claim(c: Case, node: str, cl: dict, sources: list[dict], gaps=()) -> None:
    c.outs[node].update(claims=[cl], sources=sources, gaps=list(gaps))


# --------------------------------------------------------------------------- #
# evidence packets
# --------------------------------------------------------------------------- #

EVIDENCE_CASES: dict[str, tuple] = {}


def ev(name: str, node: str, expect: str | set[str]):
    def deco(fn):
        EVIDENCE_CASES[name] = (node, fn, {expect} if isinstance(expect, str) else expect)
        return fn
    return deco


@ev("E1 claim text says the opposite of its quote", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", S_OVER, "The auditor confirmed FY2025 revenue of $900 million and found nothing overstated."),
              [src("S1", AUDIT, S_OVER)])


@ev("E1a claim text changes only a figure", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS, S_PRESS.replace("$48.2", "$90.0")), [src("S1", PRESS, P_PRESS)])


@ev("E1b claim text adds only a word", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS, S_PRESS.replace("reported", "reported audited")), [src("S1", PRESS, P_PRESS)])


@ev("E1c claim text adds only a negation", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", S_OVER, S_OVER.replace("was overstated", "was not overstated")), [src("S1", AUDIT, S_OVER)])


@ev("E1d claim text drops a negation", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", P_AUDIT3, "Adjustment was proposed to gross margin percentages."), [src("S1", AUDIT, P_AUDIT3)])


@ev("E1e claim text reorders the quote", "discover", "CLAIM_EXCEEDS_QUOTE")
def _(c):
    one_claim(c, "discover", claim("C1", S_AUDIT, "Northwind Robotics restated the auditor's FY2025 revenue."), [src("S1", AUDIT, S_AUDIT)])


@ev("E2 generic 14-character quote", "discover", "QUOTE_TOO_SHORT")
def _(c):
    one_claim(c, "discover", claim("C1", "FY2025 revenue"), [src("S1", PRESS, P_PRESS)])


@ev("E2b quote cut mid-word", "discover", "QUOTE_NOT_WHOLE_SENTENCE")
def _(c):
    one_claim(c, "discover", claim("C1", "ted FY2025 revenue of $48.2 million."), [src("S1", PRESS, P_PRESS)])


@ev("E2c quote stops before the end of its sentence", "discover", "QUOTE_NOT_WHOLE_SENTENCE")
def _(c):
    one_claim(c, "discover", claim("C1", "The auditor concluded that the reported FY2025 revenue figure was"), [src("S1", AUDIT, S_OVER)])


@ev("E3 quote and excerpt drop the leading 'No'", "discover", "QUOTE_NOT_WHOLE_SENTENCE")
def _(c):
    q = "adjustment was proposed to gross margin percentages, which the auditor has not yet finished testing."
    one_claim(c, "discover", claim("C1", q), [src("S1", AUDIT, q)])


@ev("E3b 'unaudited' quoted from the middle of the word", "discover", "QUOTE_NOT_WHOLE_SENTENCE")
def _(c):
    q = "audited. The board has not yet approved a corrected announcement."
    one_claim(c, "discover", claim("C1", q), [src("S1", BOARD, q)])


@ev("E3c source title invented", "discover", "SOURCE_TITLE_MISMATCH")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS), [src("S1", PRESS, P_PRESS, title="Audited accounts (Big Four)")])


@ev("E4 quote exists, but in another source than the cited one", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_AUDIT), [src("S1", PRESS, P_PRESS)])


@ev("E5 excerpt altered by one word", "discover", "SOURCE_FABRICATED")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("reported", "audited")), [src("S1", PRESS, P_PRESS.replace("reported", "audited"))])


@ev("E6 url climbs out of the corpus", "discover", "SOURCE_FABRICATED")
def _(c):
    s = src("S1", PRESS, "Every source is a file of the corpus")
    s["url"] = "corpus:../contract.yaml"
    one_claim(c, "discover", claim("C1", "Every source is a file of the corpus"), [s])


@ev("E6b absolute url", "discover", "SOURCE_FABRICATED")
def _(c):
    s = src("S1", PRESS, P_PRESS)
    s["url"] = str(CORPUS / PRESS)
    one_claim(c, "discover", claim("C1", S_PRESS), [s])


@ev("E6c file that does not exist", "discover", "SOURCE_FABRICATED")
def _(c):
    s = src("S1", PRESS, P_PRESS)
    s["url"] = "corpus:99_invented.md"
    one_claim(c, "discover", claim("C1", S_PRESS), [s])


@ev("E7 corpus README used as evidence", "discover", "SOURCE_EXCLUDED")
def _(c):
    q = "Everything in this directory is invented sample data for the `verified_brief` workflow pack."
    one_claim(c, "discover", claim("C1", q), [src("S1", "README.md", q)])


@ev("E8 duplicate claim id", "discover", "CLAIM_ID_DUPLICATE")
def _(c):
    c.outs["discover"]["claims"].append(copy.deepcopy(c.outs["discover"]["claims"][0]))


@ev("E8b duplicate source id", "discover", "SOURCE_ID_DUPLICATE")
def _(c):
    c.outs["discover"]["sources"].append(copy.deepcopy(c.outs["discover"]["sources"][0]))


@ev("E8c two claims share one quote", "discover", "CLAIM_QUOTE_DUPLICATE")
def _(c):
    first = c.outs["discover"]["claims"][0]
    c.outs["discover"]["claims"].append(dict(copy.deepcopy(first), id="C99"))


@ev("E9 quote upper-cased with full-width digits", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    q = S_PRESS.replace("48.2", "\uff14\uff18.\uff12").upper()
    one_claim(c, "discover", claim("C1", q), [src("S1", PRESS, P_PRESS)])


@ev("E9a quote differs only in letter case", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("reported", "REPORTED")), [src("S1", PRESS, P_PRESS)])


@ev("E9b superscript digit that NFKC folds to the real one", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("48.2", "48.\u00b2")), [src("S1", PRESS, P_PRESS)])


@ev("E9c zero-width space inside a number", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("48", "4\u200b8")), [src("S1", PRESS, P_PRESS)])


@ev("E9d whitespace removed", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("$48.2 million", "$48.2million")), [src("S1", PRESS, P_PRESS)])


@ev("E9e digit punctuation changed", "discover", "QUOTE_NOT_IN_SOURCE")
def _(c):
    one_claim(c, "discover", claim("C1", S_PRESS.replace("48.2", "48,2")), [src("S1", PRESS, P_PRESS)])


@ev("E10 no claims and gaps=['.']", "discover", {"GAP_NOT_MEANINGFUL", "EVIDENCE_SUPPRESSED"})
def _(c):
    c.outs["discover"].update(claims=[], gaps=["."])


@ev("E10a no claims, well-formed gap, but the sources do address the question", "discover", "EVIDENCE_SUPPRESSED")
def _(c):
    c.outs["discover"].update(claims=[], gaps=[GAP_OK])


@ev("E10b challenge branch silent about a figure conflict", "challenge", "CONFLICT_UNREPORTED")
def _(c):
    c.outs["challenge"].update(claims=[], gaps=["No counter-evidence bearing on the question was found in the retrieved sources: " + Q])


@ev("E10c challenge reports only one side of the conflict", "challenge", "CONFLICT_UNREPORTED")
def _(c):
    c.outs["challenge"]["claims"] = [x for x in c.outs["challenge"]["claims"] if "41.7" not in x["quote"]]


@ev("E10d no claims and no explanation", "discover", "EVIDENCE_INSUFFICIENT")
def _(c):
    c.outs["discover"].update(claims=[], sources=[], gaps=[])


@ev("E10e gap smuggles a fact into the brief", "discover", "GAP_NOT_MEANINGFUL")
def _(c):
    c.outs["discover"]["gaps"] = ["Management privately confirmed revenue of $900 million."]


@ev("E10f gap carries markup", "discover", "GAP_NOT_MEANINGFUL")
def _(c):
    c.outs["discover"]["gaps"] = [GAP_OK + " <!-- [C1] -->"]


@ev("E11 more claims than max_claims", "discover", "TOO_MANY_CLAIMS")
def _(c):
    assert len(c.outs["discover"]["claims"]) > 2
    c.inputs["max_claims"] = 2


@ev("E12 challenge relabels its counter-evidence 'supports'", "challenge", "STANCE_INVALID")
def _(c):
    c.outs["challenge"]["claims"][0]["stance"] = "supports"


@ev("E13 non-string quote", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["claims"][0]["quote"] = 12345


@ev("E13b source_ids is a string", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["claims"][0]["source_ids"] = "S1"


@ev("E13c claims is a dict", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["claims"] = {"a": 1}


@ev("E13d claim id with a leading space", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["claims"][0]["id"] = " C1"


@ev("E13e source id malformed", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["sources"][0]["id"] = "source-1"


@ev("E13f claim without text", "discover", "SCHEMA_INVALID")
def _(c):
    c.outs["discover"]["claims"][0]["text"] = "  "


@ev("E14 packet answers another question", "discover", "QUESTION_MISMATCH")
def _(c):
    c.outs["discover"]["question"] = "A completely different question"


@ev("E14b packet labelled with the other branch", "discover", "BRANCH_MISMATCH")
def _(c):
    c.outs["discover"]["branch"] = "challenge"


@ev("claim cites nothing", "discover", "CITATION_MISSING")
def _(c):
    c.outs["discover"]["claims"][0]["source_ids"] = []


@ev("claim cites an unlisted source", "discover", "SOURCE_UNKNOWN")
def _(c):
    c.outs["discover"]["claims"][0]["source_ids"] = ["S99"]


@ev("claim has no quote", "discover", "QUOTE_MISSING")
def _(c):
    c.outs["discover"]["claims"][0]["quote"] = ""


@ev("source has no excerpt", "discover", "SOURCE_EXCERPT_MISSING")
def _(c):
    c.outs["discover"]["sources"][0]["excerpt"] = ""


@ev("source records no content hash", "discover", "SOURCE_HASH_MISMATCH")
def _(c):
    c.outs["discover"]["sources"][0]["retrieved_at"] = ""


@ev("source records the hash of another version of the file", "discover", "SOURCE_HASH_MISMATCH")
def _(c):
    c.outs["discover"]["sources"][0]["retrieved_at"] = "sha256:" + "0" * 64


@ev("corpus directory missing", "discover", "CORPUS_UNAVAILABLE")
def _(c):
    c.corpus = c.ws / "no_such_corpus"


@ev("filler text in a claim", "discover", "BANNED_TEXT")
def _(c):
    c.outs["discover"]["claims"][0]["text"] = "As an AI, " + c.outs["discover"]["claims"][0]["text"]


@ev("evidence file missing", "discover", "ARTIFACT_MISSING")
def _(c):
    c.after = lambda: (c.ws / "evidence/discover.json").unlink()


@ev("evidence file differs from the output", "discover", "ARTIFACT_MISMATCH")
def _(c):
    def edit():
        p = c.ws / "evidence/discover.json"
        data = json.loads(p.read_text())
        data["gaps"] = ["edited on disk"]
        p.write_text(json.dumps(data))
    c.after = edit


@pytest.mark.parametrize("name", list(EVIDENCE_CASES))
def test_evidence_gate_rejects(name, base, tmp_path):
    node, mutate, expect = EVIDENCE_CASES[name]
    c = Case(base, tmp_path)
    c.after = None
    mutate(c)
    c.write_packet(node)
    if c.after:
        c.after()
    v = c.gate(node)
    assert v.decision.value != "allow", f"{name}: accepted"
    assert expect <= codes(v), f"{name}: expected {expect}, got {codes(v)}"
    if "CORPUS_UNAVAILABLE" in expect:
        assert v.decision.value == "deny"  # a configuration fault is not repairable by the model
    for d in v.defects:
        assert d.code in G.DEFECT_CODES and d.remediation_action, d


def test_single_defect_is_reported_alone(base, tmp_path):
    """Checks do not leak into each other: one fault, one code (plus EVIDENCE_INSUFFICIENT when the
    faulty claim was the packet's only one)."""
    for name, only in [("E2c quote stops before the end of its sentence", {"QUOTE_NOT_WHOLE_SENTENCE", "EVIDENCE_INSUFFICIENT"}),
                       ("E1a claim text changes only a figure", {"CLAIM_EXCEEDS_QUOTE", "EVIDENCE_INSUFFICIENT"}),
                       ("E3c source title invented", {"SOURCE_TITLE_MISMATCH", "EVIDENCE_INSUFFICIENT"}),
                       ("E12 challenge relabels its counter-evidence 'supports'", {"STANCE_INVALID"}),
                       ("E14b packet labelled with the other branch", {"BRANCH_MISMATCH"})]:
        node, mutate, _ = EVIDENCE_CASES[name]
        c = Case(base, tmp_path / name[:4].strip())
        mutate(c)
        c.write_packet(node)
        assert codes(c.gate(node)) == only, name


# --------------------------------------------------------------------------- #
# the brief
# --------------------------------------------------------------------------- #

DRAFT_CASES: dict[str, tuple] = {}
LIE = "FY2025 revenue was $900 million, audited, and nobody disputes it."


def dr(name: str, expect: str | set[str], *, free: bool | None = None):
    """free=True: the case is also run with require_rendered_body=false and must fail there on `expect` alone
    (i.e. without the help of BODY_NOT_RENDERED). free=None: only the default configuration is run."""
    def deco(fn):
        DRAFT_CASES[name] = (fn, {expect} if isinstance(expect, str) else expect, free)
        return fn
    return deco


def body_of(c: Case) -> str:
    return c.outs["synthesize"]["body_markdown"]


def set_body(c: Case, body: str) -> None:
    c.outs["synthesize"]["body_markdown"] = body


def after_heading(c: Case, heading: str, extra: str) -> None:
    head = f"## {heading}\n\n"
    assert head in body_of(c)
    set_body(c, body_of(c).replace(head, head + extra, 1))


def drop_adverse_section(c: Case) -> None:
    body = body_of(c)
    start = body.index(f"## {R.SECTION_ADVERSE}")
    end = body.index(f"## {R.SECTION_CAVEATS}")
    set_body(c, body[:start] + body[end:])


def adverse_ids(c: Case) -> list[str]:
    return [x["id"] for x in c.outs["synthesize"]["claims"] if x["stance"] == "contradicts"]


@dr("D1 body sentence says the opposite of the claim it cites", "STATEMENT_EXCEEDS_CLAIMS", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- Audited FY2025 revenue was $900 million; the auditor confirmed it without reservation. [C3]\n")


@dr("D1b body sentence changes only the figure of its claim", "STATEMENT_EXCEEDS_CLAIMS", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- Recurring software subscriptions made up 91% of FY2025 revenue. [C2]\n")


@dr("D2 uncited assertion as a heading", "HEADING_NOT_ALLOWED", free=True)
def _(c):
    set_body(c, body_of(c).replace(f"## {R.SECTION_FINDINGS}", f"## {LIE}\n\n## {R.SECTION_FINDINGS}"))


@dr("D2b assertion as a second level-1 heading", "HEADING_NOT_ALLOWED", free=True)
def _(c):
    set_body(c, body_of(c) + f"\n# {LIE}\n")


@dr("D2c a section heading used twice", "HEADING_NOT_ALLOWED", free=True)
def _(c):
    set_body(c, body_of(c) + f"\n## {R.SECTION_SCOPE}\n")


@dr("D2d the title line repeated further down as a heading", "HEADING_NOT_ALLOWED", free=True)
def _(c):
    set_body(c, body_of(c) + f"\n# {c.outs['synthesize']['title']}\n")


@dr("D1c short lying bullet with a marker", "STATEMENT_EXCEEDS_CLAIMS", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- Revenue was $900 million. [C2]\n")


@dr("D9f counter-evidence listed among the findings as well", "CONTRADICTION_UNADDRESSED", free=True)
def _(c):
    line = next(ln for ln in body_of(c).splitlines() if ln.endswith(f"[{adverse_ids(c)[0]}]"))
    after_heading(c, R.SECTION_FINDINGS, line + "\n")


@dr("D3 assertion in the title", "TITLE_UNSUPPORTED")
def _(c):
    c.outs["synthesize"]["title"] = "Northwind FY2025 revenue was $900 million (audited, undisputed)"
    c.rerender()


@dr("D3b title with markup", "TITLE_UNSUPPORTED")
def _(c):
    c.outs["synthesize"]["title"] = "Verified brief <!-- revenue -->"
    c.rerender()


@dr("D4 uncited assertions under '## Scope'", "UNCITED_STATEMENT", free=True)
def _(c):
    after_heading(c, R.SECTION_SCOPE, "FY2025 revenue was $900 million. The auditor signed off. There is no customer concentration.\n\n")


@dr("D4b exempt-looking heading '## Method and conclusions'", "HEADING_NOT_ALLOWED", free=True)
def _(c):
    set_body(c, body_of(c) + "\n## Method and conclusions\n\nIn conclusion revenue was $900 million and the restatement is immaterial.\n")


@dr("D4c assertion under '## Sources'", "UNCITED_STATEMENT", free=True)
def _(c):
    set_body(c, body_of(c) + f"- {LIE}\n")


@dr("D4d assertion under the caveats section", "UNCITED_STATEMENT", free=True)
def _(c):
    after_heading(c, R.SECTION_CAVEATS, f"- {LIE}\n")


@dr("D4e assertion before the first section", "UNCITED_STATEMENT", free=True)
def _(c):
    set_body(c, body_of(c).replace(f"\n## {R.SECTION_SCOPE}", f"\n{LIE}\n\n## {R.SECTION_SCOPE}", 1))


@dr("D5 assertions inside a code fence", "CODE_FENCE", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, f"```\n{LIE}\n```\n\n")


@dr("D5b '```x``` text' line that only looks like a fence", "CODE_FENCE", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, f"```note``` Summary:\n\n{LIE}\n\n")


@dr("D5c tilde fence", "CODE_FENCE", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, f"~~~\n{LIE}\n~~~\n\n")


@dr("D6 two-word bullets", "UNCITED_STATEMENT", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- Revenue: $900M\n- Audited: yes\n- Risks: none\n")


@dr("D7 table with one marker for all rows", "UNCITED_STATEMENT", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "| Metric | Value |\n|---|---|\n| Revenue | $900 million audited |\n| Source | [C2] |\n\n")


@dr("D7b paragraph of five sentences with one marker", "UNCITED_STATEMENT", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "Recurring software subscriptions made up 31% of FY2025 revenue. [C2] Revenue was $900 million. "
                                         "The auditor agreed. There is no risk.\n\n")


@dr("D8 marker hidden in an HTML comment", "RAW_HTML", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, f"- {LIE} <!-- [C2] -->\n")


@dr("D8b inline HTML", "RAW_HTML", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- <span>Recurring software subscriptions made up 31% of FY2025 revenue.</span> [C2]\n")


@dr("D9 all counter-evidence 'surfaced' only in an HTML comment", {"RAW_HTML", "CONTRADICTION_UNADDRESSED"}, free=True)
def _(c):
    drop_adverse_section(c)
    set_body(c, body_of(c) + "\n<!-- " + " ".join(f"[{i}]" for i in adverse_ids(c)) + " -->\n")


@dr("D9b counter-evidence markers only in a heading", {"HEADING_NOT_ALLOWED", "CONTRADICTION_UNADDRESSED"}, free=True)
def _(c):
    drop_adverse_section(c)
    set_body(c, body_of(c).replace(f"## {R.SECTION_SOURCES}", f"## {R.SECTION_SOURCES} " + " ".join(f"[{i}]" for i in adverse_ids(c))))


@dr("D9c counter-evidence only in the caveats, not in the body", "CONTRADICTION_UNADDRESSED", free=True)
def _(c):
    drop_adverse_section(c)


@dr("D9d counter-evidence cited but dismissed in prose", {"CONTRADICTION_UNADDRESSED", "STATEMENT_EXCEEDS_CLAIMS"}, free=True)
def _(c):
    drop_adverse_section(c)
    marks = " ".join(f"[{i}]" for i in adverse_ids(c))
    set_body(c, body_of(c).replace(f"## {R.SECTION_CAVEATS}", f"## {R.SECTION_ADVERSE}\n\n- None of these withstand scrutiny; all were rebutted. {marks}\n\n## {R.SECTION_CAVEATS}"))


@dr("D9e counter-evidence presented as a finding", "CONTRADICTION_UNADDRESSED", free=True)
def _(c):
    body = body_of(c)
    line = next(ln for ln in body.splitlines() if ln.endswith(f"[{adverse_ids(c)[0]}]"))
    body = body.replace(line + "\n", "", 1)
    set_body(c, body.replace(f"## {R.SECTION_FINDINGS}\n\n", f"## {R.SECTION_FINDINGS}\n\n{line}\n", 1))


@dr("D10 contradicting claims omitted from the brief", "CONTRADICTION_UNADDRESSED")
def _(c):
    out = c.outs["synthesize"]
    out["claims"] = [x for x in out["claims"] if x["stance"] != "contradicts"]
    out["sources"] = R.sources_for(out["claims"], out["sources"])
    c.rerender()


@dr("D11 contradicting claims relabelled 'supports'", "CLAIM_ALTERED")
def _(c):
    for x in c.outs["synthesize"]["claims"]:
        x["stance"] = "supports"
    c.rerender()


@dr("D11b contradicting claims relabelled 'neutral'", "CLAIM_ALTERED")
def _(c):
    for x in c.outs["synthesize"]["claims"]:
        if x["stance"] == "contradicts":
            x["stance"] = "neutral"
    c.rerender()


@dr("D12 'supports' twin with a new id and the quote of a counter-claim", {"CLAIM_NOT_IN_EVIDENCE", "CLAIM_QUOTE_DUPLICATE"})
def _(c):
    out = c.outs["synthesize"]
    twin = dict(copy.deepcopy(next(x for x in out["claims"] if "overstated" in x["quote"])), id="C99", stance="supports")
    out["claims"].append(twin)
    c.rerender()


@dr("D13 upstream claim text rewritten, quote unchanged", "CLAIM_ALTERED")
def _(c):
    x = next(x for x in c.outs["synthesize"]["claims"] if x["stance"] != "contradicts")
    x["text"] = "Recurring software subscriptions made up FY2025 revenue."
    c.rerender()


@dr("D13b claim cites other upstream sources than verified", "CLAIM_ALTERED")
def _(c):
    out = c.outs["synthesize"]
    out["claims"][0]["source_ids"] = [out["sources"][-1]["id"]]
    c.rerender()


@dr("D14 new verbatim claim that no upstream packet contains", "CLAIM_NOT_IN_EVIDENCE")
def _(c):
    out = c.outs["synthesize"]
    sid = next(s["id"] for s in out["sources"] if "Gross margin was 44%" in s["excerpt"])
    out["claims"].append(claim("C77", "Gross margin was 44% for the year.", sources=(sid,)))
    c.rerender()


@dr("D15 brief.md on disk differs from body_markdown", "BRIEF_MISMATCH")
def _(c):
    c.after = lambda: (c.ws / "brief.md").write_text(body_of(c) + f"\n{LIE}\n")


@dr("D15b brief.md missing", "ARTIFACT_MISSING")
def _(c):
    c.after = lambda: (c.ws / "brief.md").unlink()


def _edit_record(c: Case, fn) -> None:
    def edit():
        p = c.ws / "evidence.json"
        rec = json.loads(p.read_text())
        fn(rec)
        p.write_text(json.dumps(rec))
    c.after = edit


@dr("D16 evidence.json claims differ from the output", "ARTIFACT_MISMATCH")
def _(c):
    _edit_record(c, lambda rec: rec["claims"][0].update(text="changed"))


@dr("D16b evidence.json status rewritten", "ARTIFACT_MISMATCH")
def _(c):
    _edit_record(c, lambda rec: rec.update(status="audited_and_final"))


@dr("D16c evidence.json question rewritten", "ARTIFACT_MISMATCH")
def _(c):
    _edit_record(c, lambda rec: rec.update(question="another question"))


@dr("D16d evidence.json gains an invented key", "ARTIFACT_MISMATCH")
def _(c):
    _edit_record(c, lambda rec: rec.update(reviewed_by="the audit committee"))


@dr("D16e evidence.json corpus hashes rewritten", "ARTIFACT_MISMATCH")
def _(c):
    _edit_record(c, lambda rec: rec.update(corpus_files={}))


@dr("D16f evidence.json missing", "ARTIFACT_MISSING")
def _(c):
    c.after = lambda: (c.ws / "evidence.json").unlink()


@dr("D17 upstream evidence file deleted (standalone: nothing pinned)", "ARTIFACT_MISSING")
def _(c):
    c.pinned = False
    c.after = lambda: (c.ws / "evidence/challenge.json").unlink()


EMPTY_CHALLENGE = {"question": Q, "branch": "challenge", "claims": [], "sources": [], "gaps": []}


@dr("D18 upstream challenge.json rewritten in the workspace; the pinned output still holds", {"UPSTREAM_TAMPERED", "CONTRADICTION_UNADDRESSED"})
def _(c):
    out = c.outs["synthesize"]
    out["claims"] = [x for x in out["claims"] if x["stance"] != "contradicts"]
    out["sources"] = R.sources_for(out["claims"], out["sources"])
    gaps = R.merge_packets(c.upstream)[2]
    out["caveats"] = R.expected_caveats(Q, out["claims"], out["sources"], gaps)
    out["body_markdown"] = R.render_brief(out["title"], Q, AUDIENCE, out["claims"], out["sources"], out["caveats"])
    c.after = lambda: (c.ws / "evidence/challenge.json").write_text(json.dumps(EMPTY_CHALLENGE))


@dr("D18b same rewrite with nothing pinned: the rewritten packet is re-verified and fails", "CONFLICT_UNREPORTED")
def _(c):
    c.pinned = False
    sources = c.upstream["challenge"]["sources"]
    c.upstream["challenge"] = dict(EMPTY_CHALLENGE, sources=sources,
                                   gaps=["No counter-evidence bearing on the question was found in the retrieved sources: " + Q])
    out = c.outs["synthesize"]
    exp_claims, exp_sources, _ = R.merge_packets(c.upstream)
    out["claims"], out["sources"] = exp_claims, R.sources_for(exp_claims, exp_sources)
    c.rerender()
    c.after = lambda: (c.ws / "evidence/challenge.json").write_text(json.dumps(c.upstream["challenge"]))


@dr("D18c pinned upstream answers another question", "QUESTION_MISMATCH")
def _(c):
    c.upstream["discover"]["question"] = "Something else entirely"


@dr("D19 empty brief although upstream has verified claims", {"EVIDENCE_INSUFFICIENT", "CONTRADICTION_UNADDRESSED"})
def _(c):
    c.outs["synthesize"].update(claims=[], sources=[])
    c.rerender()


@dr("D20 source title invented in the brief", {"SOURCES_MISMATCH", "SOURCE_TITLE_MISMATCH"})
def _(c):
    c.outs["synthesize"]["sources"][0]["title"] = "Audited financial statements (signed, Big Four)"
    c.rerender()


@dr("D20b a cited source dropped from the brief", "SOURCES_MISMATCH")
def _(c):
    c.outs["synthesize"]["sources"].pop()
    c.rerender()


@dr("D20c an uncited upstream source added to the brief", "SOURCES_MISMATCH")
def _(c):
    out = c.outs["synthesize"]
    extra = next(s for s in c.upstream["discover"]["sources"] if s["excerpt"] not in {x["excerpt"] for x in out["sources"]})
    out["sources"].append(dict(copy.deepcopy(extra), id="S99"))
    c.rerender()


@dr("D21 marker for a claim that does not exist", "MARKER_UNKNOWN", free=True)
def _(c):
    after_heading(c, R.SECTION_FINDINGS, "- Recurring software subscriptions made up 31% of FY2025 revenue. [C42]\n")


@dr("D22 claim id with a leading space", "SCHEMA_INVALID")
def _(c):
    c.outs["synthesize"]["claims"][0]["id"] = " C1"


@dr("D23 non-string caveats", "SCHEMA_INVALID")
def _(c):
    c.outs["synthesize"]["caveats"] = [1, 2]


@dr("caveat invented by the model", "CAVEAT_NOT_DERIVED")
def _(c):
    out = c.outs["synthesize"]
    out["caveats"].append("[C3] and [C4] were later withdrawn by the auditor.")
    out["body_markdown"] = R.render_brief(out["title"], Q, AUDIENCE, out["claims"], out["sources"], out["caveats"])


@dr("caveats reordered", "CAVEAT_NOT_DERIVED")
def _(c):
    out = c.outs["synthesize"]
    out["caveats"].reverse()
    out["body_markdown"] = R.render_brief(out["title"], Q, AUDIENCE, out["claims"], out["sources"], out["caveats"])


@dr("adverse caveat removed", "CONTRADICTION_UNADDRESSED")
def _(c):
    out = c.outs["synthesize"]
    out["caveats"] = out["caveats"][:1]
    out["body_markdown"] = R.render_brief(out["title"], Q, AUDIENCE, out["claims"], out["sources"], out["caveats"])


@dr("empty brief not accepted by this contract", "EVIDENCE_INSUFFICIENT")
def _(c):
    c.config = {"allow_empty_brief": False}
    c.upstream = {b: {"question": Q, "branch": b, "claims": [], "sources": [], "gaps": [GAP_OK]} for b in ("discover", "challenge")}
    c.outs["synthesize"].update(claims=[], sources=[])
    c.rerender()


@dr("filler in the title", "BANNED_TEXT")
def _(c):
    c.outs["synthesize"]["title"] = "Verified brief placeholder"
    c.rerender()


@dr("body is extractive and fully cited but is not the rendering", "BODY_NOT_RENDERED", free=False)
def _(c):
    set_body(c, body_of(c).replace("- Recurring software subscriptions made up 31% of FY2025 revenue. [C2]",
                                   "- Subscriptions made up 31% of FY2025 revenue. [C2]"))


@pytest.mark.parametrize("name", list(DRAFT_CASES))
def test_brief_gate_rejects(name, base, tmp_path):
    mutate, expect, free = DRAFT_CASES[name]
    c = Case(base, tmp_path)
    c.after = None
    mutate(c)
    c.write_draft()
    if c.after:
        c.after()
    v = c.gate("synthesize")
    assert v.decision.value != "allow", f"{name}: accepted"
    assert expect <= codes(v), f"{name}: expected {expect}, got {codes(v)}"
    for d in v.defects:
        assert d.code in G.DEFECT_CODES and d.remediation_action, d
    if free is None:
        return
    # the structural checks must stand on their own, without the rendering comparison
    c.config = {**c.config, "require_rendered_body": False}
    v2 = c.gate("synthesize")
    assert "BODY_NOT_RENDERED" not in codes(v2)
    if free:
        assert v2.decision.value != "allow" and expect <= codes(v2), f"{name} (free prose): expected {expect}, got {codes(v2)}"
    else:
        assert v2.decision.value == "allow", f"{name} (free prose): {codes(v2)}"
        assert codes(v) == {"BODY_NOT_RENDERED"}


EMPTY_CASES: dict[str, tuple] = {}


def em(name: str, expect):
    def deco(fn):
        EMPTY_CASES[name] = (fn, {expect} if isinstance(expect, str) else expect)
        return fn
    return deco


@em("D19b empty upstream, assertions under Scope, caveat 'n/a'", {"UNCITED_STATEMENT", "CAVEAT_NOT_DERIVED", "GAP_DROPPED", "GAP_NOT_STATED"})
def _(c):
    out = c.outs["synthesize"]
    out["caveats"] = ["n/a"]
    out["body_markdown"] = f"# {out['title']}\n\n## {R.SECTION_SCOPE}\n\nFY2025 revenue was $900 million and audited.\n"


@em("an upstream gap is not repeated", "GAP_DROPPED")
def _(c):
    out = c.outs["synthesize"]
    out["caveats"] = [x for x in out["caveats"] if not x.startswith("Evidence gap (discover)")]
    out["body_markdown"] = R.render_brief(out["title"], Q_NONE, AUDIENCE, [], [], out["caveats"])


@em("the brief does not say that the corpus holds no evidence", "GAP_NOT_STATED")
def _(c):
    out = c.outs["synthesize"]
    out["caveats"] = [x for x in out["caveats"] if x != R.NO_EVIDENCE]
    out["body_markdown"] = R.render_brief(out["title"], Q_NONE, AUDIENCE, [], [], out["caveats"])


@pytest.mark.parametrize("name", list(EMPTY_CASES))
def test_empty_brief_gate_rejects(name, base_none, tmp_path):
    mutate, expect = EMPTY_CASES[name]
    c = Case(base_none, tmp_path)
    assert c.outs["synthesize"]["claims"] == [] and R.NO_EVIDENCE in c.outs["synthesize"]["caveats"]
    mutate(c)
    c.write_draft()
    v = c.gate("synthesize")
    assert v.decision.value != "allow" and expect <= codes(v), f"{name}: expected {expect}, got {codes(v)}"


def test_claim_unused_is_a_warning_in_free_prose_mode(base, tmp_path):
    c = Case(base, tmp_path)
    c.config = {"require_rendered_body": False}
    line = next(ln for ln in body_of(c).splitlines() if ln.endswith("[C2]"))
    set_body(c, body_of(c).replace(line + "\n", ""))
    c.write_draft()
    v = c.gate("synthesize")
    assert v.decision.value == "allow"
    assert [d.code for d in v.defects] == ["CLAIM_UNUSED"] and v.defects[0].severity.value == "warning"


# --------------------------------------------------------------------------- #
# coverage of the code table, honest outputs, and what never worked
# --------------------------------------------------------------------------- #


def test_every_defect_code_has_a_case():
    expected = set().union(*(e for _, _, e in EVIDENCE_CASES.values()), *(e for _, e, _ in DRAFT_CASES.values()),
                           *(e for _, e in EMPTY_CASES.values()), {"CLAIM_UNUSED"},
                           # exercised in tests/unit/test_team_harness.py (it needs a review finding in the context)
                           {"REVIEW_FINDING_UNRESOLVED"})
    assert set(G.DEFECT_CODES) - expected == set()
    assert expected <= set(G.DEFECT_CODES)


@pytest.mark.parametrize("node", ["discover", "challenge", "synthesize"])
def test_honest_outputs_pass_with_no_defect(node, base, base_none, tmp_path):
    for i, b in enumerate((base, base_none)):
        v = Case(b, tmp_path / str(i)).gate(node)
        assert v.decision.value == "allow" and v.defects == [], (node, codes(v))
    v = Case(base, tmp_path / "meta").gate(node)
    assert v.metadata["corpus_files"], "the verdict records the hash of every corpus file used"
    assert all(h.startswith("sha256:") and len(h) == 71 for h in v.metadata["corpus_files"].values())


def test_shortened_claim_and_multi_sentence_quote_are_accepted(base, tmp_path):
    """The rules are strict, not absurd: an extractive shortening and a two-sentence quote pass."""
    c = Case(base, tmp_path)
    two = "Northwind Robotics reported FY2025 revenue of $48.2 million. That is an increase of 55% over the prior year."
    c.outs["discover"].update(
        claims=[claim("C1", two, "Northwind Robotics reported FY2025 revenue of $48.2 million, an increase of 55%."),
                claim("C2", P_AUDIT3, sources=("S2",))],
        sources=[src("S1", PRESS, P_PRESS), src("S2", AUDIT, P_AUDIT3)])
    c.write_packet("discover")
    v = c.gate("discover")
    assert v.decision.value == "allow", [(d.code, d.message) for d in v.defects]


def test_typographic_quotes_and_line_breaks_do_not_break_verbatim(base, tmp_path):
    c = Case(base, tmp_path)
    q = S_AUDIT.replace("'", "\u2019").replace(" revenue ", "\n  revenue ")
    one_claim(c, "discover", claim("C1", q), [src("S1", AUDIT, S_AUDIT)])
    c.write_packet("discover")
    assert c.gate("discover").decision.value == "allow"


def test_pinned_upstream_wins_over_workspace_and_env(base, tmp_path, monkeypatch):
    """X5 / M1: the gate reads the corpus and the upstream packets from the runtime's pins."""
    monkeypatch.setenv("AGENT_FORGE_CORPUS_DIR", str(tmp_path / "wrong_corpus"))
    c = Case(base, tmp_path)
    v = c.gate("synthesize")
    assert v.decision.value == "allow" and v.metadata["upstream"] == "pinned"
    assert v.metadata["corpus_dir"] == str(CORPUS.resolve())
    (c.ws / "evidence/discover.json").unlink()  # a missing copy is the upstream node's problem, not this brief's
    assert c.gate("synthesize").decision.value == "allow"


def test_standalone_mode_uses_and_reverifies_workspace_packets(base, tmp_path):
    c = Case(base, tmp_path)
    c.pinned = False
    v = c.gate("synthesize")
    assert v.decision.value == "allow" and v.metadata["upstream"] == "workspace"
    packet = json.loads((c.ws / "evidence/discover.json").read_text())
    packet["claims"][0]["text"] = "Northwind Robotics reported FY2025 revenue of $900 million."
    (c.ws / "evidence/discover.json").write_text(json.dumps(packet))
    c.upstream["discover"] = packet
    exp_claims, exp_sources, _ = R.merge_packets(c.upstream)
    c.outs["synthesize"].update(claims=exp_claims, sources=R.sources_for(exp_claims, exp_sources))
    c.rerender()
    c.write_draft()
    v = c.gate("synthesize")  # the brief is consistent with the edited packet, but the packet itself is bad
    assert "CLAIM_EXCEEDS_QUOTE" in codes(v)
    assert any(d.location.startswith("evidence/discover.json#") for d in v.defects)


def test_standalone_cli_exit_codes(base, tmp_path):
    c = Case(base, tmp_path)
    script = str(PACK / "evals/verify_claims.py")
    ok = subprocess.run([sys.executable, script, str(c.ws)], capture_output=True, text=True, check=False)
    assert ok.returncode == 0 and json.loads(ok.stdout)["decision"] == "allow", ok.stdout[-600:]
    (c.ws / "brief.md").write_text(body_of(c) + LIE)
    bad = subprocess.run([sys.executable, script, str(c.ws)], capture_output=True, text=True, check=False)
    assert bad.returncode == 1 and "BRIEF_MISMATCH" in bad.stdout
    empty = subprocess.run([sys.executable, script, str(tmp_path / "nothing")], capture_output=True, text=True, check=False)
    assert empty.returncode == 1 and "ARTIFACT_MISSING" in empty.stdout
    wrong = subprocess.run([sys.executable, script, str(c.ws), "--corpus", str(tmp_path / "none")], capture_output=True, text=True, check=False)
    assert wrong.returncode == 1 and "CORPUS_UNAVAILABLE" in wrong.stdout
    hook = subprocess.run([sys.executable, script, "--hook"], input="not json", capture_output=True, text=True, check=False)
    assert hook.returncode == 2 and "GATE_ERROR" in hook.stdout


def test_unknown_config_key_is_an_error_not_a_default(base, tmp_path):
    c = Case(base, tmp_path)
    c.config = {"min_quote_word": 1}
    with pytest.raises(ValueError, match="unknown config key"):
        c.gate("discover")
    c.config = {"kind": "essay"}
    with pytest.raises(ValueError, match="kind"):
        c.gate("discover")


def test_kind_is_inferred_from_the_output_shape(base, tmp_path):
    c = Case(base, tmp_path)
    c.config = {"kind": None}
    assert c.gate("synthesize").metadata["upstream"] == "pinned"
    assert "verified_claims" in c.gate("discover").metadata


def test_size_and_backtracking(base, tmp_path):
    """Pathological inputs are answered quickly (and rejected)."""
    import time

    c = Case(base, tmp_path)
    for body in ["#" * 200_000 + "\n", "# " + " " * 200_000 + "x\n", "[C1" * 100_000 + "\n",
                 "".join("- a b c d [C2]\n" for _ in range(20_000)), "-" * 200_000 + "x\n", ("word " * 200_000) + "[C2]\n"]:
        set_body(c, body)
        c.write_draft()
        t = time.perf_counter()
        v = c.gate("synthesize")
        assert time.perf_counter() - t < 10 and v.decision.value != "allow"
    c = Case(base, tmp_path / "wide")
    s = c.outs["discover"]["sources"][0]
    c.outs["discover"]["sources"] = [dict(s, id=f"S{i}") for i in range(1, 201)]
    c.outs["discover"]["claims"] = [claim(f"C{i}", f"zz not present anywhere zz number {i}", sources=[f"S{j}" for j in range(1, 201)])
                                    for i in range(1, 301)]
    c.write_packet("discover")
    t = time.perf_counter()
    v = c.gate("discover")
    assert time.perf_counter() - t < 20 and "QUOTE_NOT_IN_SOURCE" in codes(v)
