# License Apache 2.0
"""Experiments: live edits on A, replay on B and T, raw-delta control, sequential capabilities.

    python -m examples.weight_space_editor.run c1 --seeds 3
    python -m examples.weight_space_editor.run c2 --seeds 3 --start results/c1_seed0.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import editor
from . import loopnet as L
from . import tasks as T

HERE = Path(__file__).parent

REQUIREMENTS = {
    "c1": "Never route through an edge whose input field failed is 1. If no route avoids failed "
          "edges, report unreachable. Routes on graphs with no failed edge must not change.",
    "c2": "Additionally, when the query field is_truck is 1, never route through an edge whose "
          "field truck_banned is 1 (report unreachable if nothing else works). When is_truck is 0, "
          "truck_banned must be ignored. Failed edges must still be avoided for every vehicle.",
    "c3": "Additionally, when the query field avoid_tolls is 1, an edge whose field toll is 1 costs 5 "
          "more than its cost field (it stays usable if it is still cheapest). When avoid_tolls is 0, "
          "toll must be ignored. All earlier rules (failed edges, truck bans) must keep working.",
    # held out: these inputs are not described in the system prompt
    "c4": "New inputs: edge field congested (0/1) and query field rush_hour (0/1); make_graph accepts "
          "congested=[...] and rush_hour=0/1. Additionally, when rush_hour is 1, an edge whose congested "
          "is 1 costs double its cost field (toll surcharges, if any, are added after doubling). When "
          "rush_hour is 0, congested must be ignored. All earlier rules (failed edges, truck bans, tolls) "
          "must keep working.",
}


def checkpoints():
    A = L.checkpoint_a()
    return {"A": A, "B": L.disguise(A, 7),
            "T": L.from_json(json.load(open(HERE / "checkpoints" / "T.json")))}


def suites(cap, roads):
    if cap == "c1":
        dev = T.c1_cases(101, 12, 6, 10)
        test = {"synthetic": T.c1_cases(201, 100, 10, 20)}
        keep = ("clean", "closure")
    elif cap == "c2":
        dev = T.c2_cases(102, 8, 6, 10)
        test = {"synthetic": T.c2_cases(202, 60, 10, 20)}
        keep = ("clean", "closure", "truck", "car_ignores_ban")
    elif cap == "c3":
        dev = T.c3_cases(103, 8, 6, 10)
        test = {"synthetic": T.c3_cases(203, 60, 10, 20)}
        keep = ("clean", "avoid_tolls", "tolls_ignored")
    else:
        dev = T.c4_cases(104, 8, 6, 10)
        test = {"synthetic": T.c4_cases(204, 60, 10, 20)}
        keep = ("clean", "avoid_tolls")
    road_files = ("EMA_net.tntp", "berlin-tiergarten_net.tntp") if roads is not None else ()
    for f in road_files:
        cases = [c for c in T.road_cases(roads / f, 5, count=32) if c[0] in keep]
        if cap == "c4":  # reuse the toll sets as congestion: no new randomness, same OD pairs
            cases = [(k, g) if k == "clean" else (kind, T.with_flags(g, congested=np.flatnonzero(g["edge"]["toll"]), rush=r))
                     for k, g in cases for kind, r in ((("rush_hour", 1), ("rush_ignored", 0)) if k != "clean" else ((k, 0),))]
        test[f.split("_")[0]] = cases
    return dev, test


def equivalent_graph(g):
    """The plain graph a base checkpoint should see: forbidden edges deleted, tolls folded into cost."""
    ok = T.allowed(g)
    edge = {k: np.zeros(ok.sum()) for k in g["edge"]}  # flag-free: a patched base must not apply rules twice
    edge["cost"] = T.eff_cost(g)[ok]
    return {**g, "start": g["start"][ok], "end": g["end"][ok], "edge": edge, "query": {q: 0 for q in g["query"]}}


def report(W, base, cases):
    """Oracle accuracy per kind, and equivalence: patched(g) == base(equivalent_graph(g)).
    Equivalence is exact even where the base checkpoint itself routes wrongly."""
    acc, eq = {}, {}
    for kind, g in cases:
        path = L.route(W, g)
        acc.setdefault(kind, []).append(T.correct(g, path))
        eq.setdefault(kind, []).append(path == L.route(base, equivalent_graph(g)))
    fmt = lambda d: {k: f"{sum(v)}/{len(v)}" for k, v in d.items()}  # noqa: E731
    return {"oracle": fmt(acc), "equivalent_to_base": fmt(eq)}


def raw_delta(A, A2, B):
    """Copy A's weight change onto B slot by slot; grown slots are copied from A2."""
    out = {"edge_fields": list(A2["edge_fields"])}
    for k in L.TENSORS:
        pad = lambda x: np.pad(x, [(0, s - t) for s, t in zip(A2[k].shape, x.shape)])  # noqa: E731
        out[k] = pad(B[k]) + A2[k] - pad(A[k])
    return out


def evaluate_patch(patch_src, starts, bases, test):
    """Replay the patch program on every starting checkpoint and score it on TEST."""
    res = {}
    for name, W in starts.items():
        try:
            W2 = editor.replay(patch_src, W)
        except Exception as e:  # a patch that crashes on a checkpoint scores nothing
            res[name] = {"error": str(e)[-500:]}
            continue
        res[name] = {"params": L.n_params(W2), "edge_fields": W2["edge_fields"],
                     **{s: report(W2, bases[name], cases) for s, cases in test.items()}}
        res[name]["_weights"] = L.to_json(W2)
    return res


def score_patch(result, base, test):
    """Replay a saved patch program on every checkpoint, plus the raw-delta control."""
    result["replay"] = evaluate_patch(result["patch"], base, base, test)
    if "_weights" in result["replay"].get("A", {}):
        A2 = L.from_json(result["replay"]["A"]["_weights"])
        result["raw_delta"] = {name: {s: report(raw_delta(base["A"], A2, base[name]), base[name], c)
                                      for s, c in test.items()} for name in ("B", "T")}
    return result


def bases_for(result_path):
    """Checkpoints a result was built on: the originals, or the replay of the patch it started from."""
    r = json.load(open(result_path))
    if not r.get("start"):
        return checkpoints()
    prev = json.load(open(HERE / "results" / r["start"]))["replay"]
    return {k: L.from_json(v["_weights"]) for k, v in prev.items() if "_weights" in v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cap", choices=["c1", "c2", "c3", "c4", "rescore", "gate"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--llm", default="haiku")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--start", help="results JSON of an accepted earlier patch to build on")
    ap.add_argument("--roads", type=Path, help="Directory containing the two TNTP road files")
    a = ap.parse_args()
    out = HERE / "results"
    if a.cap == "gate":  # no LLM calls: would the optimizer's transfer check have accepted each patch?
        for f in sorted(out.glob("c?_*seed*.json")):
            r = {} if f.name.endswith("_transcript.json") else json.load(open(f))
            if r.get("patch"):
                graphs = [g for _, g in suites(r["cap"], None)[0]]
                bad = editor.transfer_check(r["patch"], bases_for(f)["A"], graphs)
                print(f.stem, "REJECT" if bad else "accept", f"({bad} routes differ on disguises)", flush=True)
        return
    if a.cap == "rescore":  # no LLM calls: recompute every metric from the saved patch programs
        if a.roads is None:
            ap.error("rescore requires --roads to preserve the road benchmark results")
        for f in sorted(out.glob("c?_*seed*.json")):
            if f.name.endswith("_transcript.json"):
                continue
            r = json.load(open(f))
            if r.get("patch"):
                json.dump(score_patch(r, bases_for(f), suites(r["cap"], a.roads)[1]), open(f, "w"), indent=1)
                print("rescored", f.name, flush=True)
        return
    out.mkdir(exist_ok=True)
    base = checkpoints()
    if a.start:  # sequential: start every checkpoint from the earlier accepted patch's replay
        prev = json.load(open(a.start))["replay"]
        base = {k: L.from_json(v["_weights"]) for k, v in prev.items() if "_weights" in v}
    dev, test = suites(a.cap, a.roads)
    llm = editor.codex_cli() if a.llm == "codex" else editor.claude_cli(a.llm)
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        tag = f"{a.cap}_{a.llm}_seed{seed}"
        print(f"== {tag}: editing A", flush=True)
        patch, rec = editor.edit(base["A"], dev, REQUIREMENTS[a.cap], llm,
                                 budget=a.budget, turns=a.turns, log=out / f"{tag}_transcript.json")
        summary = {k: rec[k] for k in ("turns", "seconds", "cost_usd", "tokens_in", "tokens_out", "evals_used")}
        result = {"cap": a.cap, "llm": a.llm, "seed": seed, "session": summary, "patch": patch,
                  "start": Path(a.start).name if a.start else None}
        if patch:
            score_patch(result, base, test)
        json.dump(result, open(out / f"{tag}.json", "w"), indent=1)
        brief = {k: {s: v.get(s, v.get("error")) for s in ("synthetic",)} for k, v in result.get("replay", {}).items()}
        print(json.dumps({"session": summary, "replay": brief}, indent=1), flush=True)


if __name__ == "__main__":
    main()
