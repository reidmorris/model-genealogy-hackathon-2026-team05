"""Fork-point texts for teacher-pair contrasts (john-4; docs/lit-review-plan.md section 6, proposal 1).

Whole-text log-prob scores are dominated by content every teacher shares. Here two teachers' answers to the same
prompt are aligned word by word, and at a point where they diverge ("fork") we keep teacher A's text up to the fork
as shared context and append either A's next span or B's next span. score.py scores both texts; the analysis
(fork_stats.py) compares how much the student, relative to its base, prefers A's span over B's in the same context:

  f = [sum over span tokens of (lp_student - lp_base)](A span) - [same](B span)

Pairs: every unordered teacher pair, context from the lexicographically first teacher, first qualifying fork;
sibling pairs (large/large3, maverick/llama405) in both directions with up to --sib-forks forks.
A fork qualifies if both spans are 1..--max-span words and at least --min-ctx words of A precede it within the first
--max-ctx characters. Answers with tool calls are skipped (their scored form is rendered by the chat template).

  python challenge/build_forks.py --texts challenge/texts_sys.jsonl --out forks.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

SIBLINGS = [("large", "large3"), ("maverick", "llama405")]
WORD = re.compile(r"\S+\s*")


def words(s: str) -> list[str]:
    return WORD.findall(s)


def forks(a: str, b: str, max_ctx: int, min_ctx: int, max_span: int, k: int):
    wa, wb = words(a[: max_ctx + 200]), words(b[: max_ctx + 200])
    sm = SequenceMatcher(None, [w.strip() for w in wa], [w.strip() for w in wb], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "replace" or i1 < min_ctx:
            continue
        if not (1 <= i2 - i1 <= max_span and 1 <= j2 - j1 <= max_span):
            continue
        ctx = "".join(wa[:i1])
        if len(ctx) > max_ctx:
            break
        sa, sb = "".join(wa[i1:i2]).rstrip(), "".join(wb[j1:j2]).rstrip()
        if sa == sb or not sa or not sb:
            continue
        out.append((ctx, sa, sb))
        if len(out) >= k:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=400)
    ap.add_argument("--min-ctx", type=int, default=3)
    ap.add_argument("--max-span", type=int, default=8)
    ap.add_argument("--sib-forks", type=int, default=3)
    a = ap.parse_args()
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    by_p: dict[str, dict[str, dict]] = {}
    for t in texts:
        if t.get("tool_calls") or not t.get("resp", "").strip():
            continue
        by_p.setdefault(t["prompt_id"], {})[t["cand"]] = t
    rows, n_forks = [], 0
    for pid, d in by_p.items():
        jobs = [(A, B, 1) for A, B in itertools.combinations(sorted(d), 2) if (A, B) not in SIBLINGS]
        for A, B in SIBLINGS:
            if A in d and B in d:
                jobs += [(A, B, a.sib_forks), (B, A, a.sib_forks)]
        for A, B, k in jobs:
            for n, (ctx, sa, sb) in enumerate(forks(d[A]["resp"], d[B]["resp"], a.max_ctx, a.min_ctx, a.max_span, k)):
                n_forks += 1
                base = {key: d[A][key] for key in ("system", "prompt", "domain", "prompt_id") if key in d[A]}
                for side, span in (("A", sa), ("B", sb)):
                    rows.append(
                        dict(
                            base,
                            uid=f"{pid}|{A}|{B}|{n}|{side}",
                            cand=A if side == "A" else B,
                            ctx_teacher=A,
                            other=B,
                            side=side,
                            span_start=len(ctx),
                            resp=ctx + span,
                        )
                    )
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(by_p)} prompts, {n_forks} forks, {len(rows)} texts, {sum(len(r['resp']) for r in rows)} answer chars")


if __name__ == "__main__":
    main()
