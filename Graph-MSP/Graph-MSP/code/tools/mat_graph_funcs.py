"""
Direction- and role-aware graph tools for material synthesis graphs.

Graph schema (matprov / matsyn25):
  Node types : material, tool, activity
  Edge types :
    activity  --[uses]-->      material | tool   (inputs to the activity)
    activity  --[generates]--> material          (output of the activity)
    material  --[used_in]-->   activity          (inverse of uses)
    material  --[generated_by]--> activity       (inverse of generates)

All public methods return strings so they can be embedded directly into
the agent scratchpad without additional formatting.
"""

from __future__ import annotations

import json
from typing import Optional

# Features worth surfacing for synthesis-condition queries
_CONDITION_FIELDS = [
    "temperature", "temperature_start", "temperature_end",
    "duration",
    "pressure", "pressure_start", "pressure_end",
    "atmosphere", "atmosphere_start", "atmosphere_end",
    "rotation", "rotation_start", "rotation_end",
    "concentration", "concentration_start", "concentration_end",
    "form", "form_start", "form_end",
]

_MATERIAL_FIELDS = [
    "name", "entity_role", "purity", "purity_start", "purity_end",
    "form", "concentration", "mass", "mass_start", "mass_end",
    "length", "length_thickness", "length_diameter",
]

_MAX_LIST = 30   # cap long neighbor lists in the observation string


class MatGraphFuncs:
    """
    Provides direction-aware traversal and structured-feature extraction
    for material synthesis knowledge graphs.
    """

    def __init__(self, graph: dict) -> None:
        self._graph = graph
        self._index: dict[str, dict] = {}
        self._node_type: dict[str, str] = {}
        self._build_index()

    # ── Index construction ────────────────────────────────────────────────────

    def _build_index(self) -> None:
        for node_type_key, nodes in self._graph.items():
            node_type = node_type_key.replace("_nodes", "")
            for nid, node in nodes.items():
                self._index[nid] = node
                self._node_type[nid] = node_type

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _node(self, node_id: str) -> dict:
        if node_id not in self._index:
            raise KeyError(f"Node '{node_id}' not found in graph.")
        return self._index[node_id]

    def _neighbors(self, node_id: str, relation: str) -> list[str]:
        return self._node(node_id).get("neighbors", {}).get(relation, [])

    def _feat(self, node_id: str, key: str):
        return self._node(node_id).get("features", {}).get(key)

    @staticmethod
    def _compact(items: list[str]) -> str:
        if not items:
            return "none"
        shown = items[:_MAX_LIST]
        suffix = f" (and {len(items) - _MAX_LIST} more)" if len(items) > _MAX_LIST else ""
        return "[" + ", ".join(shown) + "]" + suffix

    @staticmethod
    def _fields_to_json(d: dict) -> str:
        clean = {k: v for k, v in d.items() if v is not None}
        return json.dumps(clean, ensure_ascii=False) if clean else "{}"

    # ── 1. Direction-aware topology tools ────────────────────────────────────

    def get_inputs(self, activity_id: str) -> str:
        """
        Get_Inputs[activity_id]
        Returns all materials and tools consumed by the given activity
        (traverses the 'uses' edge forward from the activity node).
        """
        inputs = self._neighbors(activity_id, "uses")
        if not inputs:
            return f"Activity '{activity_id}' has no recorded inputs."
        materials = [i for i in inputs if self._node_type.get(i) == "material"]
        tools     = [i for i in inputs if self._node_type.get(i) == "tool"]
        parts = []
        if materials:
            mat_names = [self._feat(m, "name") or m for m in materials]
            parts.append(f"Materials: {self._compact(mat_names)}")
        if tools:
            tool_names = [self._feat(t, "name") or t for t in tools]
            parts.append(f"Tools: {self._compact(tool_names)}")
        return "; ".join(parts) + f". (IDs: {self._compact(inputs)})"

    def get_outputs(self, activity_id: str) -> str:
        """
        Get_Outputs[activity_id]
        Returns all materials produced by the given activity
        (traverses the 'generates' edge forward from the activity node).
        """
        outputs = self._neighbors(activity_id, "generates")
        if not outputs:
            return f"Activity '{activity_id}' does not generate any material."
        names = [self._feat(m, "name") or m for m in outputs]
        return f"Generated materials: {self._compact(names)}. (IDs: {self._compact(outputs)})"

    def get_producing_activity(self, material_id: str) -> str:
        """
        Get_Producing_Activity[material_id]
        Returns the activity (or activities) that generated the given material
        (traverses the 'generated_by' edge from the material node).
        """
        producers = self._neighbors(material_id, "generated_by")
        if not producers:
            return f"Material '{material_id}' has no producing activity (it may be a raw precursor)."
        names = [self._feat(a, "name") or a for a in producers]
        return f"Producing activities: {self._compact(names)}. (IDs: {self._compact(producers)})"

    def get_consuming_activities(self, material_id: str) -> str:
        """
        Get_Consuming_Activities[material_id]
        Returns all activities that consume the given material
        (traverses the 'used_in' edge from the material node).
        """
        consumers = self._neighbors(material_id, "used_in")
        if not consumers:
            return f"Material '{material_id}' is not consumed by any recorded activity."
        names = [self._feat(a, "name") or a for a in consumers]
        return f"Consuming activities: {self._compact(names)}. (IDs: {self._compact(consumers)})"

    # ── 2. Structured-feature extraction tools ────────────────────────────────

    def get_synthesis_conditions(self, activity_id: str) -> str:
        """
        Get_Synthesis_Conditions[activity_id]
        Returns a structured JSON of the synthesis parameters for an Activity node
        (temperature, duration, pressure, atmosphere, rotation, concentration, form).
        """
        feats = self._node(activity_id).get("features", {})
        name  = feats.get("name", activity_id)
        conds = {k: feats[k] for k in _CONDITION_FIELDS if feats.get(k) is not None}
        if not conds:
            return f"No synthesis conditions recorded for activity '{name}'."
        return f"Synthesis conditions of '{name}': {self._fields_to_json(conds)}"

    def get_material_properties(self, material_id: str) -> str:
        """
        Get_Material_Properties[material_id]
        Returns structured physical properties of a Material or Tool node
        (name, entity_role, purity, form, concentration, mass, length).
        """
        feats = self._node(material_id).get("features", {})
        name  = feats.get("name", material_id)
        props = {k: feats[k] for k in _MATERIAL_FIELDS if feats.get(k) is not None}
        if not props:
            return f"No physical properties recorded for node '{name}'."
        return f"Properties of '{name}': {self._fields_to_json(props)}"

    def check_condition_conflict(self, node_a: str, node_b: str) -> str:
        """
        Check_Condition_Conflict[node_a, node_b]
        Compares synthesis conditions of two Activity nodes and highlights
        differences in temperature, duration, pressure, and atmosphere.
        Returns a side-by-side comparison as a JSON object.
        """
        feats_a = self._node(node_a).get("features", {})
        feats_b = self._node(node_b).get("features", {})
        compare_keys = ["temperature", "temperature_start", "temperature_end",
                        "duration", "pressure", "atmosphere"]
        comparison = {}
        for k in compare_keys:
            va, vb = feats_a.get(k), feats_b.get(k)
            if va is not None or vb is not None:
                comparison[k] = {node_a: va, node_b: vb, "same": va == vb}
        if not comparison:
            return "No comparable synthesis conditions found for either node."
        return f"Condition comparison ({node_a} vs {node_b}): {json.dumps(comparison, ensure_ascii=False)}"

    # ── 3. Type-filtered retrieval helpers ────────────────────────────────────

    def search_by_type(self, query_name: str, node_type: str) -> str:
        """
        Search_Material[name] / Search_Tool[name] / Search_Activity[name]
        Performs a case-insensitive substring search restricted to the given
        node_type ('material', 'tool', or 'activity').
        Returns matching node IDs and their names.
        """
        q = query_name.lower()
        matches = []
        for nid, nt in self._node_type.items():
            if nt != node_type:
                continue
            name = (self._feat(nid, "name") or "").lower()
            if q in name:
                matches.append((nid, self._feat(nid, "name") or nid))
        if not matches:
            return f"No {node_type} node found matching '{query_name}'."
        result = ", ".join(f"{nid} ('{nm}')" for nid, nm in matches[:20])
        suffix = f" (showing top 20 of {len(matches)})" if len(matches) > 20 else ""
        return f"Matching {node_type} nodes: {result}{suffix}."

    # ── 4. Path / multi-hop synthesis tools ──────────────────────────────────

    def get_next_operations(self, activity_id: str) -> str:
        """
        Get_Next_Operations[activity_id]
        Two-hop shortcut: Activity -> generated Material -> consuming Activity.
        Returns the downstream activities that directly follow the given one,
        skipping the intermediate material nodes.
        """
        outputs = self._neighbors(activity_id, "generates")
        if not outputs:
            return f"Activity '{activity_id}' has no downstream operations (it may be the final step)."
        next_ops: dict[str, str] = {}
        via: dict[str, str] = {}
        for mat_id in outputs:
            mat_name = self._feat(mat_id, "name") or mat_id
            for act_id in self._neighbors(mat_id, "used_in"):
                if act_id != activity_id:
                    next_ops[act_id] = self._feat(act_id, "name") or act_id
                    via[act_id] = mat_name
        if not next_ops:
            return f"No downstream operations found after activity '{activity_id}'."
        lines = [f"  {aid} ('{aname}', via material '{via[aid]}')"
                 for aid, aname in next_ops.items()]
        return "Next operations:\n" + "\n".join(lines)

    def get_previous_operations(self, activity_id: str) -> str:
        """
        Get_Previous_Operations[activity_id]
        Two-hop shortcut: Activity -> consumed Material -> producing Activity.
        Returns the upstream activities that directly precede the given one.
        """
        inputs = self._neighbors(activity_id, "uses")
        if not inputs:
            return f"Activity '{activity_id}' has no upstream operations (it may be the first step)."
        prev_ops: dict[str, str] = {}
        via: dict[str, str] = {}
        for mat_id in inputs:
            mat_name = self._feat(mat_id, "name") or mat_id
            for act_id in self._neighbors(mat_id, "generated_by"):
                if act_id != activity_id:
                    prev_ops[act_id] = self._feat(act_id, "name") or act_id
                    via[act_id] = mat_name
        if not prev_ops:
            return f"No upstream operations found before activity '{activity_id}'."
        lines = [f"  {aid} ('{aname}', via material '{via[aid]}')"
                 for aid, aname in prev_ops.items()]
        return "Previous operations:\n" + "\n".join(lines)

    def trace_synthesis_backbone(self, target_material_id: str,
                                  max_depth: int = 10) -> str:
        """
        Trace_Synthesis_Backbone[material_id]
        Recursively back-traces the synthesis DAG from the target material to
        all precursor materials, returning the ordered chain of key Activity nodes.
        Useful as global context for complex multi-hop QA.
        """
        visited_acts: set[str] = set()
        chain: list[tuple[int, str, str]] = []  # (depth, activity_id, activity_name)

        def _dfs(mat_id: str, depth: int) -> None:
            if depth > max_depth:
                return
            for act_id in self._neighbors(mat_id, "generated_by"):
                if act_id in visited_acts:
                    continue
                visited_acts.add(act_id)
                act_name = self._feat(act_id, "name") or act_id
                chain.append((depth, act_id, act_name))
                for inp_id in self._neighbors(act_id, "uses"):
                    if self._node_type.get(inp_id) == "material":
                        _dfs(inp_id, depth + 1)

        target_name = self._feat(target_material_id, "name") or target_material_id
        _dfs(target_material_id, 0)
        if not chain:
            return f"Material '{target_name}' ({target_material_id}) is a raw precursor with no synthesis history."
        chain.sort(key=lambda x: x[0])
        lines = [f"  [depth {d}] {aid}: '{aname}'" for d, aid, aname in chain]
        return (f"Synthesis backbone for '{target_name}' "
                f"({len(chain)} activities traced):\n" + "\n".join(lines))

    def get_all_precursors(self, target_material_id: str,
                            max_depth: int = 10) -> str:
        """
        Get_All_Precursors[material_id]
        Recursively collects ALL precursor materials needed (directly or indirectly)
        to synthesize the target material. Answers 'B1_product_precursor_tracing' tasks.
        """
        visited_mats: set[str] = set()
        precursors: list[tuple[str, str]] = []

        def _dfs(mat_id: str, depth: int) -> None:
            if depth > max_depth or mat_id in visited_mats:
                return
            visited_mats.add(mat_id)
            for act_id in self._neighbors(mat_id, "generated_by"):
                for inp_id in self._neighbors(act_id, "uses"):
                    if self._node_type.get(inp_id) == "material" and inp_id not in visited_mats:
                        inp_name = self._feat(inp_id, "name") or inp_id
                        precursors.append((inp_id, inp_name))
                        _dfs(inp_id, depth + 1)

        target_name = self._feat(target_material_id, "name") or target_material_id
        _dfs(target_material_id, 0)
        if not precursors:
            return f"Material '{target_name}' appears to be a raw precursor itself (no upstream materials found)."
        seen, unique = set(), []
        for pid, pname in precursors:
            if pid not in seen:
                seen.add(pid)
                unique.append(pname)
        return (f"All precursors for '{target_name}' "
                f"({len(unique)} total): {', '.join(unique)}")

    def count_inputs(self, activity_id: str, input_type: str = "all") -> str:
        """
        Count_Inputs[activity_id, input_type]
        Counts inputs of the given type for an activity.
        input_type: 'material', 'tool', or 'all'.
        """
        inputs = self._neighbors(activity_id, "uses")
        if input_type == "all":
            count = len(inputs)
        else:
            count = sum(1 for i in inputs if self._node_type.get(i) == input_type)
        act_name = self._feat(activity_id, "name") or activity_id
        return f"Activity '{act_name}' has {count} {input_type} input(s)."

    # ── Legacy compatibility (keeps old graph_funcs interface alive) ───────────

    def check_neighbours(self, node: str, neighbor_type: Optional[str] = None) -> str:
        if neighbor_type:
            return str(self._neighbors(node, neighbor_type))
        return str(self._node(node).get("neighbors", {}))

    def check_nodes(self, node: str, feature: Optional[str] = None) -> str:
        feats = self._node(node).get("features", {})
        if feature:
            return str(feats.get(feature, f"Feature '{feature}' not found."))
        return str(feats)

    def check_degree(self, node: str, neighbor_type: str) -> str:
        return str(len(self._neighbors(node, neighbor_type)))
