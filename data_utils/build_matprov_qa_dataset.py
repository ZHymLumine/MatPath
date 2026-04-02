import argparse
import json
import random
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import networkx as nx


def as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_numeric(value: Any) -> float | None:
    text = as_text(value).lower().replace(",", "")
    if not text:
        return None
    m = re.search(r"-?\d+(\.\d+)?", text)
    if not m:
        return None
    num = float(m.group(0))
    if "°c" in text or " c" in text:
        return num + 273.15
    if "k" in text:
        return num
    return num


def load_graphcot_json(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Graph-CoT JSON should be a dictionary.")
    return payload


def build_graph(graph_json: dict[str, dict[str, dict[str, Any]]]) -> tuple[nx.DiGraph, dict[str, str]]:
    g = nx.DiGraph()
    node_type: dict[str, str] = {}
    edge_set: set[tuple[str, str, str]] = set()

    for bucket in ("material_nodes", "tool_nodes", "activity_nodes"):
        nodes = graph_json.get(bucket, {})
        ntype = bucket.replace("_nodes", "")
        if not isinstance(nodes, dict):
            continue
        for nid, payload in nodes.items():
            nid = str(nid)
            features = payload.get("features", {}) if isinstance(payload, dict) else {}
            if not isinstance(features, dict):
                features = {}
            node_type[nid] = ntype
            g.add_node(nid, node_type=ntype, **features)

    for bucket in ("material_nodes", "tool_nodes", "activity_nodes"):
        nodes = graph_json.get(bucket, {})
        if not isinstance(nodes, dict):
            continue
        for nid, payload in nodes.items():
            nid = str(nid)
            neighbors = payload.get("neighbors", {}) if isinstance(payload, dict) else {}
            if not isinstance(neighbors, dict):
                continue
            src_type = node_type.get(nid, "unknown")
            for rel, ids in neighbors.items():
                if not isinstance(ids, list):
                    continue
                for v in ids:
                    v = str(v)
                    dst_type = node_type.get(v, "unknown")
                    if rel in {"used_in", "uses"} and src_type in {"material", "tool"} and dst_type == "activity":
                        edge_set.add((nid, v, "usage"))
                    elif rel in {"used_in", "uses"} and src_type == "activity" and dst_type in {"material", "tool"}:
                        edge_set.add((v, nid, "usage"))
                    elif rel in {"generated_by", "generates"} and src_type == "activity" and dst_type in {"material", "tool"}:
                        edge_set.add((nid, v, "generation"))
                    elif rel in {"generated_by", "generates"} and src_type in {"material", "tool"} and dst_type == "activity":
                        edge_set.add((v, nid, "generation"))

    for u, v, rel in edge_set:
        if u in node_type and v in node_type:
            g.add_edge(u, v, relation=rel)
    return g, node_type


def infer_entity_role(g: nx.DiGraph, node_id: str) -> str:
    d = g.nodes[node_id]
    role = as_text(d.get("entity_role"))
    if role:
        return role
    indeg, outdeg = g.in_degree(node_id), g.out_degree(node_id)
    if indeg == 0 and outdeg > 0:
        return "precursor"
    if indeg > 0 and outdeg > 0:
        return "intermediate"
    if indeg > 0 and outdeg == 0:
        return "product"
    return "isolated"


def label(g: nx.DiGraph, n: str) -> str:
    return as_text(g.nodes[n].get("label") or g.nodes[n].get("name") or n)


def find_precursors_for_product(g: nx.DiGraph, product: str, max_depth: int = 10) -> list[str]:
    q = deque([(product, 0)])
    seen = {product}
    precursors: set[str] = set()
    while q:
        cur, depth = q.popleft()
        if depth >= max_depth:
            continue
        for pred in g.predecessors(cur):
            if pred in seen:
                continue
            seen.add(pred)
            if g.nodes[pred].get("node_type") in {"material", "tool"} and infer_entity_role(g, pred) == "precursor":
                precursors.add(pred)
            q.append((pred, depth + 1))
    return sorted(precursors)


def make_qa_samples(g: nx.DiGraph, node_type: dict[str, str], max_per_task: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []

    materials = [n for n in g.nodes if node_type.get(n) == "material"]
    tools = [n for n in g.nodes if node_type.get(n) == "tool"]
    activities = [n for n in g.nodes if node_type.get(n) == "activity"]
    entities = [n for n in g.nodes if node_type.get(n) in {"material", "tool"}]

    rng.shuffle(materials)
    rng.shuffle(activities)
    rng.shuffle(entities)

    # Task A1: precursor purity query.
    c = 0
    for n in materials:
        if infer_entity_role(g, n) != "precursor":
            continue
        p = as_text(g.nodes[n].get("purity"))
        if not p:
            continue
        samples.append(
            {
                "task": "A1_node_attribute",
                "difficulty": "easy",
                "question": f"What is the purity of precursor material '{label(g, n)}'?",
                "answer": p,
                "evidence": {"node_ids": [n], "edge_ids": []},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task A2: tools used in a specific activity.
    c = 0
    for a in activities:
        used_tools = [u for u in g.predecessors(a) if node_type.get(u) == "tool" and g.edges[u, a].get("relation") == "usage"]
        if not used_tools:
            continue
        ans = ", ".join(sorted(label(g, x) for x in used_tools))
        samples.append(
            {
                "task": "A2_activity_tools",
                "difficulty": "easy",
                "question": f"Which tools are used in activity '{label(g, a)}'?",
                "answer": ans,
                "evidence": {"node_ids": [a] + used_tools, "edge_ids": [[u, a] for u in used_tools]},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task B1: precursor set tracing for final product.
    c = 0
    for e in entities:
        if infer_entity_role(g, e) != "product":
            continue
        precs = find_precursors_for_product(g, e)
        if len(precs) < 2:
            continue
        ans = ", ".join(sorted(label(g, x) for x in precs[:10]))
        samples.append(
            {
                "task": "B1_product_precursor_tracing",
                "difficulty": "medium",
                "question": f"List the precursor entities required to synthesize final product '{label(g, e)}'.",
                "answer": ans,
                "evidence": {"node_ids": [e] + precs[:20], "edge_ids": []},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task B2: operation sequence before intermediate.
    c = 0
    for e in entities:
        if infer_entity_role(g, e) != "intermediate":
            continue
        ancestor_acts = []
        for pred in g.predecessors(e):
            if node_type.get(pred) == "activity" and g.edges[pred, e].get("relation") == "generation":
                ancestor_acts.append(pred)
        if not ancestor_acts:
            continue
        ans = ", ".join(sorted(label(g, x) for x in ancestor_acts[:8]))
        samples.append(
            {
                "task": "B2_intermediate_pre_ops",
                "difficulty": "medium",
                "question": f"Which operations directly generate intermediate entity '{label(g, e)}'?",
                "answer": ans,
                "evidence": {"node_ids": [e] + ancestor_acts[:8], "edge_ids": [[a, e] for a in ancestor_acts[:8]]},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task C1: alternative synthesis without a forbidden tool.
    c = 0
    products = [n for n in entities if infer_entity_role(g, n) == "product"]
    rng.shuffle(products)
    for p in products:
        generators = [a for a in g.predecessors(p) if node_type.get(a) == "activity" and g.edges[a, p].get("relation") == "generation"]
        if len(generators) < 2:
            continue
        route_tools: dict[str, set[str]] = {}
        for a in generators:
            route_tools[a] = {u for u in g.predecessors(a) if node_type.get(u) == "tool" and g.edges[u, a].get("relation") == "usage"}
        base = None
        alt = None
        forbidden_tool = None
        for a in generators:
            for t in route_tools[a]:
                candidate = [b for b in generators if b != a and t not in route_tools[b]]
                if candidate:
                    base = a
                    alt = candidate[0]
                    forbidden_tool = t
                    break
            if forbidden_tool:
                break
        if forbidden_tool is None or alt is None:
            continue
        samples.append(
            {
                "task": "C1_tool_constrained_alternative",
                "difficulty": "hard",
                "question": (
                    f"Can product '{label(g, p)}' be synthesized without using tool '{label(g, forbidden_tool)}'? "
                    f"If yes, provide one alternative activity."
                ),
                "answer": f"Yes. Alternative activity: '{label(g, alt)}'.",
                "evidence": {
                    "node_ids": [p, forbidden_tool, base, alt],
                    "edge_ids": [[base, p], [alt, p]],
                },
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task C1b: infeasible synthesis under tool ban (hard no-answer).
    c = 0
    for p in products:
        generators = [a for a in g.predecessors(p) if node_type.get(a) == "activity" and g.edges[a, p].get("relation") == "generation"]
        if len(generators) != 1:
            continue
        a = generators[0]
        used_tools = [u for u in g.predecessors(a) if node_type.get(u) == "tool" and g.edges[u, a].get("relation") == "usage"]
        if not used_tools:
            continue
        forbidden = used_tools[0]
        samples.append(
            {
                "task": "C1b_tool_constrained_infeasible",
                "difficulty": "hard",
                "question": (
                    f"Can product '{label(g, p)}' be synthesized without using tool '{label(g, forbidden)}' "
                    f"based on the current graph?"
                ),
                "answer": "No. No alternative activity is found in the current graph.",
                "evidence": {"node_ids": [p, a, forbidden], "edge_ids": [[a, p], [forbidden, a]]},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task C2: temperature-constrained feasibility.
    c = 0
    for p in products:
        generators = [a for a in g.predecessors(p) if node_type.get(a) == "activity" and g.edges[a, p].get("relation") == "generation"]
        vals = [(a, parse_numeric(g.nodes[a].get("temperature"))) for a in generators]
        vals = [(a, v) for a, v in vals if v is not None]
        if len(vals) < 2:
            continue
        vals = sorted(vals, key=lambda x: x[1])
        threshold = vals[len(vals) // 2][1]
        feasible = [a for a, v in vals if v <= threshold]
        if not feasible:
            continue
        ans = f"Yes. One feasible activity: '{label(g, feasible[0])}'."
        samples.append(
            {
                "task": "C2_temp_constrained_feasibility",
                "difficulty": "hard",
                "question": f"Can product '{label(g, p)}' be synthesized under temperature <= {threshold:.1f} K?",
                "answer": ans,
                "evidence": {"node_ids": [p] + [a for a, _ in vals[:4]], "edge_ids": [[a, p] for a, _ in vals[:4]]},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task C2b: strict temperature infeasibility (hard no-answer).
    c = 0
    for p in products:
        generators = [a for a in g.predecessors(p) if node_type.get(a) == "activity" and g.edges[a, p].get("relation") == "generation"]
        vals = [(a, parse_numeric(g.nodes[a].get("temperature"))) for a in generators]
        vals = [(a, v) for a, v in vals if v is not None]
        if not vals:
            continue
        min_t = min(v for _, v in vals)
        threshold = max(0.0, min_t - 50.0)
        samples.append(
            {
                "task": "C2b_temp_constrained_infeasible",
                "difficulty": "hard",
                "question": f"Can product '{label(g, p)}' be synthesized under temperature <= {threshold:.1f} K?",
                "answer": "No. No feasible generating activity satisfies this temperature limit.",
                "evidence": {"node_ids": [p] + [a for a, _ in vals[:5]], "edge_ids": [[a, p] for a, _ in vals[:5]]},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # Task C3: immediate causal predecessor step (hard multi-hop).
    c = 0
    for p in products:
        cur_entity = p
        chain: list[str] = []
        seen = set()
        while True:
            gens = [a for a in g.predecessors(cur_entity) if node_type.get(a) == "activity" and g.edges[a, cur_entity].get("relation") == "generation"]
            if not gens:
                break
            a = sorted(gens, key=lambda x: label(g, x))[0]
            if a in seen:
                break
            seen.add(a)
            chain.append(a)
            prev_entities = [e for e in g.predecessors(a) if node_type.get(e) in {"material", "tool"} and g.edges[e, a].get("relation") == "usage"]
            if not prev_entities:
                break
            # Prefer intermediate entities to follow the main chain.
            interm = [e for e in prev_entities if infer_entity_role(g, e) == "intermediate"]
            if interm:
                cur_entity = sorted(interm, key=lambda x: label(g, x))[0]
            else:
                break
            if len(chain) >= 8:
                break

        if len(chain) < 2:
            continue
        target_act = chain[0]
        prev_act = chain[1]
        samples.append(
            {
                "task": "C3_causal_predecessor_step",
                "difficulty": "hard",
                "question": (
                    f"When synthesizing product '{label(g, p)}', which activity should be executed "
                    f"immediately before activity '{label(g, target_act)}'?"
                ),
                "answer": f"'{label(g, prev_act)}'.",
                "evidence": {"node_ids": [p, target_act, prev_act], "edge_ids": []},
            }
        )
        c += 1
        if c >= max_per_task:
            break

    # De-duplicate by question.
    uniq: dict[str, dict[str, Any]] = {}
    for s in samples:
        q = s["question"]
        if q not in uniq:
            uniq[q] = s
    return list(uniq.values())


def split_dataset(samples: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    xs = list(samples)
    rng.shuffle(xs)
    n = len(xs)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.1)
    return {
        "train": xs[:n_train],
        "dev": xs[n_train : n_train + n_dev],
        "test": xs[n_train + n_dev :],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_mcq_samples(samples: list[dict[str, Any]], seed: int, num_choices: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    num_choices = max(2, num_choices)

    by_task_answers: dict[str, list[str]] = defaultdict(list)
    global_answers: list[str] = []
    for s in samples:
        ans = as_text(s.get("answer"))
        task = as_text(s.get("task"))
        if ans:
            by_task_answers[task].append(ans)
            global_answers.append(ans)

    # Deduplicate while preserving order.
    def uniq(xs: list[str]) -> list[str]:
        seen = set()
        out = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    by_task_answers = {k: uniq(v) for k, v in by_task_answers.items()}
    global_answers = uniq(global_answers)

    mcq_rows: list[dict[str, Any]] = []
    for s in samples:
        qid = as_text(s.get("qid"))
        question = as_text(s.get("question"))
        answer = as_text(s.get("answer"))
        task = as_text(s.get("task"))
        if not question or not answer:
            continue

        pool = [x for x in by_task_answers.get(task, []) if x != answer]
        if len(pool) < (num_choices - 1):
            pool.extend([x for x in global_answers if x != answer and x not in pool])
        pool = uniq(pool)

        distractors = pool[:]
        rng.shuffle(distractors)
        distractors = distractors[: max(0, num_choices - 1)]

        choices = distractors + [answer]
        if len(choices) < num_choices:
            # Pad with synthetic "None of the above"-style distractors only if needed.
            while len(choices) < num_choices:
                choices.append(f"Not {answer}")
        rng.shuffle(choices)
        answer_idx = choices.index(answer)

        row = {
            "qid": qid,
            "task": task,
            "difficulty": as_text(s.get("difficulty")),
            "question": question,
            "choices": choices,
            "answer_index": answer_idx,
            "answer": answer,
            "answer_label": chr(ord("A") + answer_idx),
        }
        if "evidence" in s:
            row["evidence"] = s["evidence"]
        mcq_rows.append(row)
    return mcq_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MatPROV QA dataset from Graph-CoT graph JSON.")
    parser.add_argument(
        "--graph-json",
        type=str,
        default="/home/yzhang/research/Matagent-bench/MatPath/graphs/matprov_unified_graph.graphcot.json",
        help="Input graph JSON in Graph-CoT format.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/yzhang/research/Matagent-bench/MatPath/Graph-CoT/data/processed_data/matprov",
        help="Output directory for generated QA dataset.",
    )
    parser.add_argument(
        "--max-per-task",
        type=int,
        default=100000,
        help="Maximum number of samples per task.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument(
        "--build-mcq",
        action="store_true",
        help="Also build multiple-choice QA files.",
    )
    parser.add_argument(
        "--mcq-choices",
        type=int,
        default=4,
        help="Number of choices per MCQ question.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_json = load_graphcot_json(Path(args.graph_json))
    g, node_type = build_graph(graph_json)
    samples = make_qa_samples(g, node_type, max_per_task=args.max_per_task, seed=args.seed)

    for i, s in enumerate(samples):
        s["qid"] = str(i)

    splits = split_dataset(samples, seed=args.seed)

    # Full dataset with metadata/evidence.
    write_jsonl(output_dir / "data_full.jsonl", samples)
    for split_name, rows in splits.items():
        write_jsonl(output_dir / f"{split_name}_full.jsonl", rows)

    # Graph-CoT compatible (question/answer + task/difficulty/evidence for analysis).
    simple_rows = [
        {
            "qid": s["qid"],
            "task": s.get("task", ""),
            "difficulty": s.get("difficulty", ""),
            "question": s["question"],
            "answer": s["answer"],
            "evidence": s.get("evidence", {}),
        }
        for s in samples
    ]
    write_jsonl(output_dir / "data.json", simple_rows)
    for split_name, rows in splits.items():
        slim = [
            {
                "qid": s["qid"],
                "task": s.get("task", ""),
                "difficulty": s.get("difficulty", ""),
                "question": s["question"],
                "answer": s["answer"],
                "evidence": s.get("evidence", {}),
            }
            for s in rows
        ]
        write_jsonl(output_dir / f"{split_name}.json", slim)

    mcq_stats: dict[str, Any] = {}
    if args.build_mcq:
        mcq_all = build_mcq_samples(samples, seed=args.seed, num_choices=args.mcq_choices)
        write_jsonl(output_dir / "data_mcq_full.jsonl", mcq_all)
        def _mcq_slim(x: dict[str, Any]) -> dict[str, Any]:
            row = {
                "qid": x["qid"],
                "task": x.get("task", ""),
                "difficulty": x.get("difficulty", ""),
                "question": x["question"],
                "choices": x["choices"],
                "answer_index": x["answer_index"],
                "answer_label": x["answer_label"],
                "answer": x.get("answer", ""),
            }
            if "evidence" in x:
                row["evidence"] = x["evidence"]
            return row

        write_jsonl(output_dir / "data_mcq.json", [_mcq_slim(x) for x in mcq_all])

        split_qid_set = {k: {as_text(x.get("qid")) for x in v} for k, v in splits.items()}
        for split_name in ("train", "dev", "test"):
            rows = [x for x in mcq_all if as_text(x.get("qid")) in split_qid_set[split_name]]
            write_jsonl(output_dir / f"{split_name}_mcq_full.jsonl", rows)
            write_jsonl(output_dir / f"{split_name}_mcq.json", [_mcq_slim(x) for x in rows])
        mcq_stats = {"num_mcq_samples": len(mcq_all), "mcq_choices": args.mcq_choices}

    task_counts = defaultdict(int)
    diff_counts = defaultdict(int)
    for s in samples:
        task_counts[s["task"]] += 1
        diff_counts[s["difficulty"]] += 1

    stats = {
        "num_samples": len(samples),
        "task_counts": dict(task_counts),
        "difficulty_counts": dict(diff_counts),
        "splits": {k: len(v) for k, v in splits.items()},
        "graph_stats": {"num_nodes": g.number_of_nodes(), "num_edges": g.number_of_edges()},
        "mcq": mcq_stats,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved dataset to: {output_dir}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

