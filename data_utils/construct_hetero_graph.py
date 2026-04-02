import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import networkx as nx


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def first_jsonld_value(field: Any, fallback: str = "") -> str:
    if isinstance(field, list):
        for item in field:
            if isinstance(item, dict):
                text = as_text(item.get("@value"))
                if text:
                    return text
            elif isinstance(item, str):
                text = as_text(item)
                if text:
                    return text
    elif isinstance(field, dict):
        text = as_text(field.get("@value"))
        if text:
            return text
    elif isinstance(field, str):
        text = as_text(field)
        if text:
            return text
    return fallback


def normalize_key(text: str) -> str:
    return " ".join(as_text(text).lower().split())


def parse_jsonl(path: Path, max_records: int = 0) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if max_records > 0 and idx > max_records:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_matprov_property_ids(context_path: Path) -> list[str]:
    payload = json.loads(context_path.read_text(encoding="utf-8"))
    context = payload.get("@context", {})
    property_ids: set[str] = set()
    if not isinstance(context, dict):
        return []
    for value in context.values():
        if isinstance(value, dict):
            prop_id = as_text(value.get("@id"))
            if prop_id.startswith("matprov:"):
                property_ids.add(prop_id)
    return sorted(property_ids)


def extract_matprov_properties(item: dict[str, Any], property_ids: list[str]) -> dict[str, Any]:
    # Extract all schema-defined matprov:* properties and keep unknown ones as well.
    props: dict[str, Any] = {}
    for prop_id in property_ids:
        short_key = prop_id.split("matprov:", 1)[-1]
        raw_value = item.get(prop_id)
        if raw_value is None:
            raw_value = item.get(short_key)
        value = first_jsonld_value(raw_value)
        props[prop_id] = value if value else None

    for key, raw_value in item.items():
        if isinstance(key, str) and key.startswith("matprov:") and key not in props:
            value = first_jsonld_value(raw_value)
            props[key] = value if value else None
    return props


def canonical_prop_signature(props: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for key in sorted(props.keys()):
        value = props.get(key)
        pairs.append((as_text(key), as_text(value)))
    return tuple(pairs)


def collapse_graph_with_merge_keys(
    graph: nx.DiGraph,
    merge_key_by_node: dict[str, tuple[Any, ...]],
) -> nx.DiGraph:
    collapsed = nx.DiGraph()
    merged_id_by_key: dict[tuple[Any, ...], str] = {}
    old_to_new: dict[str, str] = {}
    key_counts: Counter = Counter()

    for node_id, data in graph.nodes(data=True):
        old_id = str(node_id)
        merge_key = merge_key_by_node[old_id]
        if merge_key not in merged_id_by_key:
            node_type = as_text(data.get("node_type")) or "node"
            key_counts[node_type] += 1
            new_id = f"{node_type}_{key_counts[node_type]}"
            merged_id_by_key[merge_key] = new_id
            collapsed.add_node(new_id, **dict(data))
        old_to_new[old_id] = merged_id_by_key[merge_key]

    for u, v, edge_data in graph.edges(data=True):
        nu = old_to_new[str(u)]
        nv = old_to_new[str(v)]
        if collapsed.has_edge(nu, nv):
            continue
        collapsed.add_edge(nu, nv, **dict(edge_data))
    return collapsed


def assign_entity_roles(graph: nx.DiGraph) -> None:
    for node_id, data in graph.nodes(data=True):
        ntype = as_text(data.get("node_type"))
        if ntype not in {"material", "tool"}:
            continue
        indeg = graph.in_degree(node_id)
        outdeg = graph.out_degree(node_id)
        if indeg == 0 and outdeg > 0:
            role = "precursor"
        elif indeg > 0 and outdeg > 0:
            role = "intermediate"
        elif outdeg == 0 and indeg > 0:
            role = "product"
        else:
            role = "isolated"
        data["entity_role"] = role


def build_unified_hetero_graph(
    records: Iterable[dict[str, Any]],
    matprov_property_ids: list[str],
) -> tuple[nx.DiGraph, dict[str, Any]]:
    # Build a directed heterogeneous graph over all records with node merging.
    graph_raw = nx.DiGraph()
    stats = Counter()

    for rec_idx, record in enumerate(records, start=1):
        doi = as_text(record.get("doi")) or "unknown_doi"
        process_id = as_text(record.get("process_id")) or f"record_{rec_idx}"
        sample_uid = f"{doi}::{process_id}::{rec_idx}"
        graph_data = record.get("prov_jsonld", {}).get("@graph", [])
        if not isinstance(graph_data, list):
            stats["invalid_graph_records"] += 1
            continue

        local_to_global_id: dict[str, str] = {}
        stats["records"] += 1

        for item in graph_data:
            if not isinstance(item, dict):
                continue
            obj_type = as_text(item.get("@type"))
            local_id = as_text(item.get("@id"))

            if obj_type == "Entity":
                label = first_jsonld_value(item.get("label"), local_id or "unknown_entity")
                entity_type = normalize_key(first_jsonld_value(item.get("type"), "material")) or "material"
                matprov_props = extract_matprov_properties(item, matprov_property_ids)
                if entity_type not in {"material", "tool"}:
                    entity_type = "material"
                global_id = f"entity::{sample_uid}::{local_id or 'unknown'}"
                graph_raw.add_node(
                    global_id,
                    node_type=entity_type,
                    label=label,
                    entity_type=entity_type,
                    matprov_props=matprov_props,
                    purity=first_jsonld_value(item.get("matprov:purity")),
                    form=first_jsonld_value(item.get("matprov:form")),
                )
                stats[f"{entity_type}_nodes_raw"] += 1
                if local_id:
                    local_to_global_id[local_id] = global_id

            elif obj_type == "Activity":
                label = first_jsonld_value(item.get("label"), local_id or "unknown_activity")
                matprov_props = extract_matprov_properties(item, matprov_property_ids)
                global_act_id = f"activity::{sample_uid}::{local_id or 'unknown'}"
                graph_raw.add_node(
                    global_act_id,
                    node_type="activity",
                    label=label,
                    matprov_props=matprov_props,
                    temperature=first_jsonld_value(item.get("matprov:temperature")),
                    duration=first_jsonld_value(item.get("matprov:duration")),
                    atmosphere=first_jsonld_value(item.get("matprov:atmosphere")),
                    pressure=first_jsonld_value(item.get("matprov:pressure")),
                    doi=doi,
                    process_id=process_id,
                )
                stats["activity_nodes_raw"] += 1
                if local_id:
                    local_to_global_id[local_id] = global_act_id

        for item in graph_data:
            if not isinstance(item, dict):
                continue
            obj_type = as_text(item.get("@type"))
            if obj_type == "Usage":
                u = local_to_global_id.get(as_text(item.get("entity")))
                v = local_to_global_id.get(as_text(item.get("activity")))
                if u and v:
                    graph_raw.add_edge(u, v, relation="usage")
                    stats["usage_edges"] += 1
                else:
                    stats["dangling_usage_edges"] += 1
            elif obj_type == "Generation":
                u = local_to_global_id.get(as_text(item.get("activity")))
                v = local_to_global_id.get(as_text(item.get("entity")))
                if u and v:
                    graph_raw.add_edge(u, v, relation="generation")
                    stats["generation_edges"] += 1
                else:
                    stats["dangling_generation_edges"] += 1

    assign_entity_roles(graph_raw)
    merge_key_by_node: dict[str, tuple[Any, ...]] = {}
    for node_id, data in graph_raw.nodes(data=True):
        ntype = as_text(data.get("node_type"))
        label_key = normalize_key(as_text(data.get("label")))
        prop_sig = canonical_prop_signature(data.get("matprov_props", {}))
        if ntype in {"material", "tool"}:
            role = as_text(data.get("entity_role")) or "isolated"
            key = (ntype, role, label_key, prop_sig)
        else:
            key = (ntype, label_key, prop_sig)
        merge_key_by_node[str(node_id)] = key

    graph = collapse_graph_with_merge_keys(graph_raw, merge_key_by_node)
    assign_entity_roles(graph)

    role_counter = Counter()
    for _, data in graph.nodes(data=True):
        ntype = as_text(data.get("node_type"))
        if ntype in {"material", "tool"}:
            role_counter[as_text(data.get("entity_role")) or "isolated"] += 1

    summary = {
        "records": int(stats["records"]),
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "num_material_nodes_raw": int(stats["material_nodes_raw"]),
        "num_tool_nodes_raw": int(stats["tool_nodes_raw"]),
        "num_activity_nodes_raw": int(stats["activity_nodes_raw"]),
        "num_material_nodes": sum(
            1 for _, d in graph.nodes(data=True) if as_text(d.get("node_type")) == "material"
        ),
        "num_tool_nodes": sum(
            1 for _, d in graph.nodes(data=True) if as_text(d.get("node_type")) == "tool"
        ),
        "num_activity_nodes": sum(
            1 for _, d in graph.nodes(data=True) if as_text(d.get("node_type")) == "activity"
        ),
        "num_usage_edges": int(stats["usage_edges"]),
        "num_generation_edges": int(stats["generation_edges"]),
        "num_dangling_usage_edges": int(stats["dangling_usage_edges"]),
        "num_dangling_generation_edges": int(stats["dangling_generation_edges"]),
        "num_invalid_graph_records": int(stats["invalid_graph_records"]),
        "num_precursor_entities": int(role_counter["precursor"]),
        "num_intermediate_entities": int(role_counter["intermediate"]),
        "num_product_entities": int(role_counter["product"]),
        "num_isolated_entities": int(role_counter["isolated"]),
    }
    return graph, summary


def to_graphcot_graph_json(graph: nx.DiGraph) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {
        "material_nodes": {},
        "tool_nodes": {},
        "activity_nodes": {},
    }

    for node_id, data in graph.nodes(data=True):
        node_type = as_text(data.get("node_type"))
        if node_type not in {"material", "tool", "activity"}:
            continue
        bucket_key = f"{node_type}_nodes"
        features: dict[str, Any] = {}

        if node_type in {"material", "tool"}:
            features["name"] = data.get("label")
            features["label"] = data.get("label")
            features["entity_type"] = data.get("entity_type")
            features["entity_role"] = data.get("entity_role")
            features["purity"] = data.get("purity")
            features["form"] = data.get("form")
        else:
            features["name"] = data.get("label")
            features["label"] = data.get("label")
            features["doi"] = data.get("doi")
            features["process_id"] = data.get("process_id")
            features["temperature"] = data.get("temperature")
            features["duration"] = data.get("duration")
            features["atmosphere"] = data.get("atmosphere")
            features["pressure"] = data.get("pressure")

        matprov_props = data.get("matprov_props", {})
        if isinstance(matprov_props, dict):
            for prop_id, prop_value in matprov_props.items():
                short_key = prop_id.split("matprov:", 1)[-1] if prop_id.startswith("matprov:") else prop_id
                features[short_key] = prop_value

        out[bucket_key][str(node_id)] = {"features": features, "neighbors": {}}

    for u, v, edge_data in graph.edges(data=True):
        relation = as_text(edge_data.get("relation"))
        if not relation:
            continue
        u = str(u)
        v = str(v)
        u_type = as_text(graph.nodes[u].get("node_type"))
        v_type = as_text(graph.nodes[v].get("node_type"))

        if u_type in {"material", "tool"} and v_type == "activity" and relation == "usage":
            out[f"{u_type}_nodes"][u]["neighbors"].setdefault("used_in", []).append(v)
            out["activity_nodes"][v]["neighbors"].setdefault("uses", []).append(u)
        elif u_type == "activity" and v_type in {"material", "tool"} and relation == "generation":
            out["activity_nodes"][u]["neighbors"].setdefault("generates", []).append(v)
            out[f"{v_type}_nodes"][v]["neighbors"].setdefault("generated_by", []).append(u)
        else:
            out[f"{u_type}_nodes"][u]["neighbors"].setdefault(relation, []).append(v)

    for bucket in out.values():
        for node in bucket.values():
            neighbors = node["neighbors"]
            for key, ids in list(neighbors.items()):
                neighbors[key] = sorted(set(str(x) for x in ids))

    return out


def save_graph_pickle(graph: nx.DiGraph, output_path: Path) -> None:
    # NetworkX APIs for gpickle changed across versions, so use stdlib pickle for compatibility.
    with output_path.open("wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a unified heterogeneous graph from MatPROV JSONL.")
    parser.add_argument(
        "--input",
        type=str,
        default="/home/yzhang/research/Matagent-bench/raw_data/MatPROV.jsonl",
        help="Input MatPROV JSONL path.",
    )
    parser.add_argument(
        "--output-graph",
        type=str,
        default="/home/yzhang/research/Matagent-bench/MatPath/graphs/matprov_unified_graph.gpickle",
        help="Output graph path (.gpickle).",
    )
    parser.add_argument(
        "--output-summary",
        type=str,
        default="/home/yzhang/research/Matagent-bench/MatPath/graphs/matprov_unified_graph.summary.json",
        help="Output summary JSON path.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Optional max number of JSONL records to read, 0 means all records.",
    )
    parser.add_argument(
        "--schema-context",
        type=str,
        default="/home/yzhang/research/Matagent-bench/raw_data/matprov-schema/context.jsonld",
        help="Schema context JSON-LD path used to extract all matprov:* properties.",
    )
    parser.add_argument(
        "--output-graphcot-json",
        type=str,
        default="/home/yzhang/research/Matagent-bench/MatPath/graphs/matprov_unified_graph.graphcot.json",
        help="Output Graph-CoT style graph JSON path.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_graph_path = Path(args.output_graph)
    output_summary_path = Path(args.output_summary)
    output_graphcot_json_path = Path(args.output_graphcot_json)
    schema_context_path = Path(args.schema_context)
    output_graph_path.parent.mkdir(parents=True, exist_ok=True)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_graphcot_json_path.parent.mkdir(parents=True, exist_ok=True)
    matprov_property_ids = load_matprov_property_ids(schema_context_path)

    graph, summary = build_unified_hetero_graph(
        parse_jsonl(input_path, max_records=args.max_records),
        matprov_property_ids=matprov_property_ids,
    )
    summary["num_schema_matprov_properties"] = len(matprov_property_ids)

    save_graph_pickle(graph, output_graph_path)
    output_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    graphcot_payload = to_graphcot_graph_json(graph)
    output_graphcot_json_path.write_text(
        json.dumps(graphcot_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved graph to: {output_graph_path}")
    print(f"Saved summary to: {output_summary_path}")
    print(f"Saved Graph-CoT graph JSON to: {output_graphcot_json_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()