import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


BASE_DIR = Path("/home/yzhang/research/Matagent-bench")
MATSYN_DIR = BASE_DIR / "raw_data" / "matsyn25"
OUTPUT_FILE = BASE_DIR / "raw_data" / "MatPROV-DM-DAG.jsonl"

FIXED_CONTEXT = [
    {"xsd": "http://www.w3.org/2001/XMLSchema#", "prov": "http://www.w3.org/ns/prov#"},
    "https://openprovenance.org/prov-jsonld/context.jsonld",
    "https://matprov-project.github.io/matprov-schema/releases/1.0/context.jsonld",
]

STAGE_ORDER = {"pretreatment": 0, "synthesis": 1, "posttreatment": 2}

MATPROV_ALLOWED_KEYS = {
    "matprov:temperature",
    "matprov:temperature_start",
    "matprov:temperature_end",
    "matprov:temperature_rate",
    "matprov:duration",
    "matprov:pressure",
    "matprov:pressure_start",
    "matprov:pressure_end",
    "matprov:pressure_rate",
    "matprov:mass",
    "matprov:mass_start",
    "matprov:mass_end",
    "matprov:mass_rate",
    "matprov:length",
    "matprov:length_start",
    "matprov:length_end",
    "matprov:length_rate",
    "matprov:length_width",
    "matprov:length_height",
    "matprov:length_thickness",
    "matprov:length_diameter",
    "matprov:purity",
    "matprov:purity_start",
    "matprov:purity_end",
    "matprov:purity_rate",
    "matprov:concentration",
    "matprov:concentration_start",
    "matprov:concentration_end",
    "matprov:concentration_rate",
    "matprov:rotation",
    "matprov:rotation_start",
    "matprov:rotation_end",
    "matprov:rotation_rate",
    "matprov:atmosphere",
    "matprov:atmosphere_start",
    "matprov:atmosphere_end",
    "matprov:atmosphere_rate",
    "matprov:form",
    "matprov:form_start",
    "matprov:form_end",
    "matprov:form_rate",
}

# Keep compatibility with normalization style in matprov-experiments.
MATPROV_KEY_ALIASES = {
    "matprov:width": "matprov:length_width",
    "matprov:height": "matprov:length_height",
    "matprov:thickness": "matprov:length_thickness",
    "matprov:diameter": "matprov:length_diameter",
}


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str):
        text = value.strip()
        return text == "" or text.lower() == "nan"
    return False


def as_text(value: Any) -> str:
    if is_missing(value):
        return ""
    return str(value).strip()


def xsd_string(value: str) -> list[dict[str, str]]:
    return [{"@value": value, "@type": "xsd:string"}]


def en_label(value: str) -> list[dict[str, str]]:
    return [{"@value": value, "@language": "EN"}]


def parse_python_literal(text: Any) -> Any:
    raw = as_text(text)
    if not raw:
        return None
    try:
        return ast.literal_eval(raw)
    except Exception:
        return None


def split_stage_substep_id(substep_id: str) -> tuple[int, int]:
    sid = as_text(substep_id)
    stage_rank = 99
    if "-pre-" in sid:
        stage_rank = STAGE_ORDER["pretreatment"]
    elif "-syn-" in sid:
        stage_rank = STAGE_ORDER["synthesis"]
    elif "-pos-" in sid:
        stage_rank = STAGE_ORDER["posttreatment"]
    number_match = re.search(r"-(?:pre|syn|pos)-(\d+)$", sid)
    order = int(number_match.group(1)) if number_match else 999999
    return stage_rank, order


def normalize_matprov_key(key: str) -> str:
    key = MATPROV_KEY_ALIASES.get(key, key)
    return key


def merge_unique(values: list[str]) -> str:
    return "; ".join(dict.fromkeys([v for v in values if v]))


def parse_operation_field(raw_field: Any, value_key: str) -> list[str]:
    parsed = parse_python_literal(raw_field)
    values: list[str] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                value = as_text(item.get(value_key))
                if value:
                    values.append(value)
    return values


def parse_environment_list(raw_env: Any) -> list[str]:
    parsed = parse_python_literal(raw_env)
    if isinstance(parsed, list):
        return [as_text(item) for item in parsed if as_text(item)]
    text = as_text(raw_env)
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        quoted = re.findall(r"'([^']+)'", text)
        return [item.strip() for item in quoted if item.strip()]
    return [text]


def parse_equipments(raw_equipments: Any) -> list[dict[str, str]]:
    parsed = parse_python_literal(raw_equipments)
    tools: list[dict[str, str]] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = as_text(item.get("Name"))
                if not name:
                    continue
                tools.append(
                    {
                        "name": name,
                        "model": as_text(item.get("Model")),
                        "manufacturer": as_text(item.get("Manufacturer")),
                        "type": as_text(item.get("Type")),
                    }
                )
    return tools


def parse_steps_fallback(raw_steps: Any) -> list[dict[str, str]]:
    text = as_text(raw_steps)
    if not text:
        return []
    output: list[dict[str, str]] = []
    for stage_name, stage_code in [
        ("pretreatments", "pre"),
        ("synthesis", "syn"),
        ("posttreatments", "pos"),
    ]:
        match = re.search(rf"'{stage_name}'\s*:\s*\[(.*?)\]", text, flags=re.DOTALL)
        if not match:
            continue
        section = match.group(1)
        lines = re.findall(r"'([^']+)'", section)
        for index, line in enumerate(lines, 1):
            output.append(
                {
                    "substep_id": f"fallback-{stage_code}-{index}",
                    "substep": line.strip(),
                    "stage": {
                        "pre": "pretreatment",
                        "syn": "synthesis",
                        "pos": "posttreatment",
                    }[stage_code],
                }
            )
    return output


def clean_step_label(step_text: str) -> str:
    text = as_text(step_text)
    return re.sub(r"^\s*\d+\.\s*", "", text)


@dataclass
class IdFactory:
    entity_idx: int = 1
    activity_idx: int = 1

    def new_entity(self) -> str:
        eid = f"e{self.entity_idx}"
        self.entity_idx += 1
        return eid

    def new_activity(self) -> str:
        aid = f"a{self.activity_idx}"
        self.activity_idx += 1
        return aid


class GraphBuilder:
    def __init__(self) -> None:
        self.ids = IdFactory()
        self.graph: list[dict[str, Any]] = []
        self.edges: list[tuple[str, str]] = []

    def add_entity(self, label: str, entity_type: str, attrs: dict[str, str] | None = None) -> str:
        eid = self.ids.new_entity()
        node: dict[str, Any] = {
            "@type": "Entity",
            "@id": eid,
            "label": en_label(label),
            "type": [{"@value": entity_type}],
        }
        if attrs:
            for key, value in attrs.items():
                key = normalize_matprov_key(key)
                if key in MATPROV_ALLOWED_KEYS and as_text(value):
                    node[key] = xsd_string(as_text(value))
        self.graph.append(node)
        return eid

    def add_activity(self, label: str, attrs: dict[str, str] | None = None) -> str:
        aid = self.ids.new_activity()
        node: dict[str, Any] = {"@type": "Activity", "@id": aid, "label": en_label(label)}
        if attrs:
            for key, value in attrs.items():
                key = normalize_matprov_key(key)
                if key in MATPROV_ALLOWED_KEYS and as_text(value):
                    node[key] = xsd_string(as_text(value))
        self.graph.append(node)
        return aid

    def add_usage(self, activity_id: str, entity_id: str) -> None:
        self.graph.append({"@type": "Usage", "activity": activity_id, "entity": entity_id})
        self.edges.append((entity_id, activity_id))

    def add_generation(self, activity_id: str, entity_id: str) -> None:
        self.graph.append({"@type": "Generation", "activity": activity_id, "entity": entity_id})
        self.edges.append((activity_id, entity_id))

    def assert_dag(self) -> None:
        adjacency: dict[str, list[str]] = {}
        nodes: set[str] = set()
        for src, dst in self.edges:
            nodes.add(src)
            nodes.add(dst)
            adjacency.setdefault(src, []).append(dst)
            adjacency.setdefault(dst, [])

        color: dict[str, int] = {node: 0 for node in nodes}

        def dfs(node: str) -> bool:
            color[node] = 1
            for nxt in adjacency[node]:
                if color[nxt] == 1:
                    return False
                if color[nxt] == 0 and not dfs(nxt):
                    return False
            color[node] = 2
            return True

        for node in nodes:
            if color[node] == 0 and not dfs(node):
                raise ValueError("Cycle detected in generated provenance graph.")


def build_material_nodes(builder: GraphBuilder, process_material_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    reactants: list[str] = []
    targets: list[str] = []
    for _, row in process_material_df.iterrows():
        name = as_text(row.get("material"))
        if not name:
            continue
        attrs = {
            "matprov:form": as_text(row.get("form")),
            "matprov:purity": as_text(row.get("purity")),
            "matprov:mass": as_text(row.get("mass")),
            "matprov:atmosphere": as_text(row.get("state")),
        }
        for source_key, matprov_key in [
            ("chemical_formula", "matprov:concentration"),
            ("formula_note", "matprov:form_rate"),
            ("color", "matprov:form_start"),
            ("hazards", "matprov:atmosphere_rate"),
            ("storage", "matprov:atmosphere_end"),
            ("source", "matprov:concentration_rate"),
        ]:
            value = as_text(row.get(source_key))
            if value:
                attrs[matprov_key] = value

        entity_id = builder.add_entity(label=name, entity_type="material", attrs=attrs)
        is_target = as_text(row.get("is_target")).lower() in {"yes", "true", "1"}
        if is_target:
            targets.append(entity_id)
        else:
            reactants.append(entity_id)
    return reactants, targets


def build_tool_nodes(builder: GraphBuilder, process_synthesis_df: pd.DataFrame) -> list[str]:
    tools: list[str] = []
    seen: set[str] = set()
    for _, row in process_synthesis_df.iterrows():
        for tool in parse_equipments(row.get("equipments")):
            norm_name = tool["name"].lower()
            if norm_name in seen:
                continue
            seen.add(norm_name)
            attrs = {}
            if tool["model"]:
                attrs["matprov:form"] = f"model={tool['model']}"
            if tool["manufacturer"]:
                attrs["matprov:concentration"] = f"manufacturer={tool['manufacturer']}"
            if tool["type"]:
                attrs["matprov:atmosphere"] = f"category={tool['type']}"
            tool_id = builder.add_entity(label=tool["name"], entity_type="tool", attrs=attrs)
            tools.append(tool_id)
    return tools


def build_activity_nodes(
    builder: GraphBuilder, process_steps_df: pd.DataFrame, fallback_steps: list[dict[str, str]]
) -> list[str]:
    if process_steps_df.empty:
        activity_ids: list[str] = []
        sorted_fallback = sorted(
            fallback_steps,
            key=lambda x: split_stage_substep_id(as_text(x.get("substep_id"))),
        )
        for step in sorted_fallback:
            label = clean_step_label(as_text(step.get("substep"))) or "process step"
            activity_ids.append(builder.add_activity(label=label, attrs=None))
        return activity_ids

    rows: list[dict[str, Any]] = process_steps_df.to_dict(orient="records")
    rows.sort(key=lambda r: split_stage_substep_id(as_text(r.get("substep_id"))))
    activity_ids: list[str] = []
    for row in rows:
        duration_values = parse_operation_field(row.get("react_time"), "time")
        temp_values = parse_operation_field(row.get("react_temperature"), "temperature")
        pressure_values = parse_operation_field(row.get("react_pressure"), "pressure")
        env_values = parse_environment_list(row.get("env_or_solv"))

        attrs = {
            "matprov:duration": merge_unique(duration_values),
            "matprov:temperature": merge_unique(temp_values),
            "matprov:pressure": merge_unique(pressure_values),
            "matprov:atmosphere": merge_unique(env_values),
        }
        label = clean_step_label(as_text(row.get("substep"))) or "process step"
        activity_ids.append(builder.add_activity(label=label, attrs=attrs))
    return activity_ids


def connect_as_dag(
    builder: GraphBuilder,
    activity_ids: list[str],
    reactant_ids: list[str],
    tool_ids: list[str],
    target_ids: list[str],
) -> None:
    if not activity_ids:
        return

    first_activity = activity_ids[0]
    for rid in reactant_ids:
        builder.add_usage(first_activity, rid)
    for tid in tool_ids:
        builder.add_usage(first_activity, tid)

    if len(activity_ids) == 1:
        if target_ids:
            for target in target_ids:
                builder.add_generation(first_activity, target)
        else:
            output_id = builder.add_entity("processed sample", "material")
            builder.add_generation(first_activity, output_id)
        return

    previous_output: str | None = None
    for index, activity_id in enumerate(activity_ids):
        is_last = index == len(activity_ids) - 1
        if previous_output:
            builder.add_usage(activity_id, previous_output)
            for tid in tool_ids:
                builder.add_usage(activity_id, tid)

        if is_last:
            if target_ids:
                for target in target_ids:
                    builder.add_generation(activity_id, target)
            else:
                # Always generate a new final entity to keep the graph acyclic.
                final_output = builder.add_entity("processed sample", "material")
                builder.add_generation(activity_id, final_output)
            continue

        intermediate = builder.add_entity(f"intermediate sample {index + 1}", "material")
        builder.add_generation(activity_id, intermediate)
        previous_output = intermediate


def build_one_record(
    process_id: str,
    process_synthesis_df: pd.DataFrame,
    process_material_df: pd.DataFrame,
    process_steps_df: pd.DataFrame,
) -> dict[str, Any]:
    first_row = process_synthesis_df.iloc[0]
    doi = as_text(first_row.get("doi"))
    label = as_text(first_row.get("process_name_new")) or as_text(first_row.get("process_name")) or process_id

    builder = GraphBuilder()
    reactants, targets = build_material_nodes(builder, process_material_df)
    tools = build_tool_nodes(builder, process_synthesis_df)
    fallback_steps = parse_steps_fallback(first_row.get("steps"))
    activities = build_activity_nodes(builder, process_steps_df, fallback_steps)
    connect_as_dag(builder, activities, reactants, tools, targets)
    builder.assert_dag()

    return {
        "doi": doi,
        "label": label,
        "process_id": process_id,
        "prov_jsonld": {"@context": FIXED_CONTEXT, "@graph": builder.graph},
    }


def main() -> None:
    synthesis_df = pd.read_csv(MATSYN_DIR / "1.material_synthesis.csv")
    material_df = pd.read_csv(MATSYN_DIR / "2.material%26reactant.csv")
    steps_df = pd.read_csv(MATSYN_DIR / "3.material_synthesis_steps.csv")

    records: list[dict[str, Any]] = []
    process_ids = synthesis_df["process_id"].dropna().astype(str).tolist()
    for process_id in process_ids:
        process_synthesis = synthesis_df[synthesis_df["process_id"] == process_id]
        process_material = material_df[material_df["process_id"] == process_id]
        process_steps = steps_df[steps_df["process_id"] == process_id]
        records.append(
            build_one_record(
                process_id=process_id,
                process_synthesis_df=process_synthesis,
                process_material_df=process_material,
                process_steps_df=process_steps,
            )
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Generated {len(records)} records -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
