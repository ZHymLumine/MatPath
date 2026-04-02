"""
Prompt templates for Graph-CoT.

Replaces langchain ChatPromptTemplate with a lightweight dataclass so the
code has zero dependency on any specific langchain version.
"""

from dataclasses import dataclass
from typing import List, Tuple


# ── Minimal prompt abstraction (no langchain required) ────────────────────────

@dataclass
class _Message:
    """Mimics langchain's BaseMessage with a .content attribute."""
    role: str
    content: str


class SimplePrompt:
    """
    Drop-in replacement for ChatPromptTemplate.from_messages([...]).

    Usage:
        prompt = SimplePrompt(system_template, human_template)
        msgs   = prompt.format_messages(key=value, ...)
        # msgs[-1].content  → the formatted human turn (used by HF models)
        # msgs[0].content   → the system message (used by GPT)
    """

    def __init__(self, system_template: str, human_template: str) -> None:
        self._system = system_template
        self._human  = human_template

    def format_messages(self, **kwargs) -> List[_Message]:
        kwargs.setdefault("mcq_hint", "")
        kwargs.setdefault("plan_hint", "")
        system_content = self._system.format(**kwargs) if "{" in self._system else self._system
        human_content  = self._human.format(**kwargs)
        return [
            _Message(role="system", content=system_content),
            _Message(role="user",   content=human_content),
        ]


# ── Graph schema descriptions ─────────────────────────────────────────────────

_MAT_GRAPH_DEF = (
    "There are three types of nodes: material, tool, and activity.\n"
    "Material nodes represent chemical substances or intermediate products. "
    "Their key features are: name, entity_role (precursor/product/intermediate), "
    "purity, form, concentration, mass, temperature, pressure.\n"
    "Tool nodes represent experimental equipment. Their key feature is: name.\n"
    "Activity nodes represent synthesis operations (e.g., dissolving, annealing, sintering). "
    "Their key features are: name, temperature, duration, pressure, atmosphere, rotation.\n"
    "Edges are directed and causally meaningful:\n"
    "  activity --[uses]--> material | tool  "
    "(the activity consumes these materials/tools as inputs)\n"
    "  activity --[generates]--> material    "
    "(the activity produces this material as output)\n"
    "  material --[used_in]--> activity      "
    "(inverse of 'uses')\n"
    "  material --[generated_by]--> activity "
    "(inverse of 'generates')\n"
    "IMPORTANT: 'uses' = inputs; 'generates' = outputs. Never confuse the two directions."
)

GRAPH_DEFINITION = {
    'maple': (
        "There are three types of nodes in the graph: paper, author and venue.\n"
        "Paper nodes have features: title, abstract, year and label. "
        "Author nodes have features: name. Venue nodes have features: name.\n"
        "Paper nodes are linked to author nodes, venue nodes, reference nodes and cited_by nodes. "
        "Author nodes are linked to paper nodes. Venue nodes are linked to paper nodes."
    ),
    'biomedical': (
        "There are eleven types of nodes in the graph: Anatomy, Biological Process, "
        "Cellular Component, Compound, Disease, Gene, Molecular Function, Pathway, "
        "Pharmacologic Class, Side Effect, Symptom.\nEach node has name feature.\n"
        "There are these types of edges: Anatomy-downregulates-Gene, Anatomy-expresses-Gene, "
        "Anatomy-upregulates-Gene, Compound-binds-Gene, Compound-causes-Side Effect, "
        "Compound-downregulates-Gene, Compound-palliates-Disease, Compound-resembles-Compound, "
        "Compound-treats-Disease, Compound-upregulates-Gene, Disease-associates-Gene, "
        "Disease-downregulates-Gene, Disease-localizes-Anatomy, Disease-presents-Symptom, "
        "Disease-resembles-Disease, Disease-upregulates-Gene, Gene-covaries-Gene, "
        "Gene-interacts-Gene, Gene-participates-Biological Process, "
        "Gene-participates-Cellular Component, Gene-participates-Molecular Function, "
        "Gene-participates-Pathway, Gene-regulates-Gene, Pharmacologic Class-includes-Compound."
    ),
    'legal': (
        "There are four types of nodes in the graph: opinion, opinion_cluster, docket, and court.\n"
        "Opinion nodes have features: plain_text. "
        "Opinion_cluster nodes have features: syllabus, judges, case_name, attorneys. "
        "Docket nodes have features: pacer_case_id, case_name. "
        "Court nodes have features: full_name, start_date, end_date, citation_string.\n"
        "Opinion nodes are linked to their reference nodes and cited_by nodes, "
        "as well as their opinion_cluster nodes. Opinion_cluster nodes are linked to opinion nodes "
        "and docket nodes. Docket nodes are linked to opinion_cluster nodes and court nodes. "
        "Court nodes are linked to docket nodes."
    ),
    'amazon': (
        "There are two types of nodes in the graph: item and brand.\n"
        "Item nodes have features: title, description, price, img, category. "
        "Brand nodes have features: name.\n"
        "Item nodes are linked to their brand nodes, also_viewed_item nodes, "
        "buy_after_viewing_item nodes, also_bought_item nodes, bought_together_item nodes. "
        "Brand nodes are linked to their item nodes."
    ),
    'goodreads': (
        "There are four types of nodes in the graph: book, author, publisher, and series.\n"
        "Book nodes have features: country_code, language_code, is_ebook, title, description, "
        "format, num_pages, publication_year, url, popular_shelves, and genres. "
        "Author nodes have features: name. Publisher nodes have features: name. "
        "Series nodes have features: title and description.\n"
        "Book nodes are linked to their author nodes, publisher nodes, series nodes and "
        "similar_books nodes. Author nodes are linked to their book nodes. "
        "Publisher nodes are linked to their book nodes. Series nodes are linked to their book nodes."
    ),
    'dblp': (
        "There are three types of nodes in the graph: paper, author and venue.\n"
        "Paper nodes have features: title, abstract, keywords, lang, and year. "
        "Author nodes have features: name and organization. Venue nodes have features: name.\n"
        "Paper nodes are linked to their author nodes, venue nodes, reference nodes "
        "(the papers this paper cite) and cited_by nodes (other papers which cite this paper). "
        "Author nodes are linked to their paper nodes. Venue nodes are linked to their paper nodes."
    ),
    'matprov':  _MAT_GRAPH_DEF,
    'matsyn25': _MAT_GRAPH_DEF,
}

# ── Tool instructions ─────────────────────────────────────────────────────────

_GENERIC_TOOLS = """\
(1) RetrieveNode[keyword] — which retrieves the related node from the graph according to the corresponding query.
(2) NodeFeature[node_id, feature] — returns the value of a specific feature of a node.
(3) NodeDegree[node_id, neighbor_type] — counts the number of neighbors of a given type.
(4) NeighbourCheck[node_id, neighbor_type] — lists the neighbor IDs of a given type.\
"""

_MAT_TOOLS = """\
(1) RetrieveNode[keyword] — semantic search over all node types; returns the best-matching node ID.
(2) Search_Material[name] — type-filtered search restricted to material nodes.
(3) Search_Tool[name] — type-filtered search restricted to tool nodes.
(4) Search_Activity[name] — type-filtered search restricted to activity nodes.
(5) NodeFeature[node_id, feature] — returns the value of a specific feature of a node.
(6) Get_Material_Properties[node_id] — returns structured physical properties of a material or tool node \
(purity, form, concentration, mass, etc.) as a JSON object.
(7) Get_Synthesis_Conditions[node_id] — returns structured synthesis parameters of an activity node \
(temperature, duration, pressure, atmosphere, etc.) as a JSON object.
(8) Get_Inputs[activity_id] — lists all materials and tools consumed by an activity (follows 'uses' edges).
(9) Get_Outputs[activity_id] — lists all materials produced by an activity (follows 'generates' edges).
(10) Get_Producing_Activity[material_id] — finds the activity that synthesized a given material \
(follows 'generated_by' edges). Returns None if the material is a raw precursor.
(11) Get_Consuming_Activities[material_id] — lists activities that use a given material downstream \
(follows 'used_in' edges).
(12) Get_Next_Operations[activity_id] — two-hop shortcut: returns the activities that directly follow \
the given one (Activity → generated_material → consuming_Activity).
(13) Get_Previous_Operations[activity_id] — two-hop shortcut: returns the activities that directly \
precede the given one (Activity → consumed_material → producing_Activity).
(14) Get_All_Precursors[material_id] — recursively collects ALL precursor materials required to \
synthesize the target material (full upstream traversal).
(15) Trace_Synthesis_Backbone[material_id] — returns the ordered chain of key Activity nodes from \
the target material back to its raw precursors (global synthesis context).
(16) Check_Condition_Conflict[node_a, node_b] — compares synthesis conditions of two Activity nodes \
and highlights differences in temperature, duration, pressure, and atmosphere.
(17) Count_Inputs[activity_id, input_type] — counts inputs of type 'material', 'tool', or 'all'.
(18) NodeDegree[node_id, neighbor_type] — counts the number of neighbors of a given relation type.
(19) NeighbourCheck[node_id, neighbor_type] — lists raw neighbor IDs of a given relation type.
(20) Finish[answer] — submit the final answer.\
"""

# ── Prompt templates ──────────────────────────────────────────────────────────

_GENERIC_INSTRUCTION = (
    "Solve a question answering task with interleaving Thought, Interaction with Graph, "
    "Feedback from Graph steps. In Thought step, think about what information is needed. "
    "In Interaction step, use one of the following functions:\n"
    "{tool_instructions}\n"
    "You may take as many steps as necessary.\n"
    "Here are some examples:\n{examples}\n(END OF EXAMPLES)\n"
    "Definition of the graph: {graph_definition}\n"
    "{plan_hint}"
    "Question: {question} "
    "Please answer by providing node main feature (e.g., names) rather than node IDs. "
    "When writing an action, output ONLY a single tool call in exact format ToolName[argument]. "
    "Do NOT output prefixes like 'Action 1:', do NOT output tool index numbers like '13:', and do NOT add explanations. "
    "{mcq_hint}"
    "{scratchpad}"
)

_GENERIC_INSTRUCTION_ZEROSHOT = (
    "Solve a question answering task with interleaving Thought, Interaction with Graph, "
    "Feedback from Graph steps. In Thought step, think about what information is needed. "
    "In Interaction step, use one of the following functions:\n"
    "{tool_instructions}\n"
    "You may take as many steps as necessary.\n"
    "Definition of the graph: {graph_definition}\n"
    "{plan_hint}"
    "Question: {question} "
    "Please answer by providing node main feature (e.g., names) rather than node IDs. "
    "When writing an action, output ONLY a single tool call in exact format ToolName[argument]. "
    "Do NOT output prefixes like 'Action 1:', do NOT output tool index numbers like '13:', and do NOT add explanations. "
    "{mcq_hint}"
    "{scratchpad}"
)

# Constraint appended to Finish[] calls for MCQ questions
MCQ_FINISH_HINT = (
    "This is a multiple-choice question. "
    "You MUST call Finish[X] where X is ONLY the single option letter (A, B, C, or D). "
    "Do NOT include the option text, explanations, or any other characters. "
    "Example: Finish[B]\n"
)

_MAT_SYSTEM = (
    "You are an expert AI assistant specializing in materials science and chemical synthesis. "
    "You reason step-by-step over a knowledge graph of synthesis procedures to answer questions "
    "about materials, tools, activities, and their relationships. "
    "Always distinguish between inputs (uses) and outputs (generates) of an activity. "
    "Prefer type-specific tools (Search_Material, Get_Inputs, etc.) over generic ones."
)

_GENERIC_SYSTEM = "You are a helpful AI bot."

# ── Public prompt objects ─────────────────────────────────────────────────────

graph_agent_prompt = SimplePrompt(
    system_template="{system_message}",
    human_template=_GENERIC_INSTRUCTION,
)

graph_agent_prompt_zeroshot = SimplePrompt(
    system_template="{system_message}",
    human_template=_GENERIC_INSTRUCTION_ZEROSHOT,
)


# ── Rule-Based Tool Plans (task → recommended tool sequence) ──────────────
TASK_TOOL_PLANS = {
    "A1_node_attribute": (
        "1. Search_Material[entity_name] → find the material node.\n"
        "2. Get_Material_Properties[node_id] → extract the requested attribute.\n"
        "3. Finish[answer]"
    ),
    "A2_activity_tools": (
        "1. Search_Activity[activity_description] → find the activity node.\n"
        "2. Get_Inputs[activity_id] → list all input materials and tools.\n"
        "3. Finish[tool names from the result]"
    ),
    "B1_product_precursor_tracing": (
        "1. Search_Material[product_name] → find the target product node.\n"
        "2. Get_All_Precursors[material_id] → recursively collect all upstream precursors.\n"
        "3. Finish[list of precursor names]"
    ),
    "B2_intermediate_pre_ops": (
        "1. Search_Material[intermediate_name] → find the intermediate material node.\n"
        "2. Get_Producing_Activity[material_id] → find activities that generate it.\n"
        "3. Finish[activity names]"
    ),
    "C1_tool_constrained_alternative": (
        "1. Search_Material[product_name] → find the product node.\n"
        "2. Get_Producing_Activity[material_id] → find all producing activities.\n"
        "3. Get_Inputs[activity_id] → for each activity, check if the constrained tool is used.\n"
        "4. If an alternative activity exists without the constrained tool → Finish[Yes, alternative activity].\n"
        "5. Otherwise → Finish[No]"
    ),
    "C1b_tool_constrained_infeasible": (
        "1. Search_Material[product_name] → find the product node.\n"
        "2. Get_Producing_Activity[material_id] → find all producing activities.\n"
        "3. Get_Inputs[activity_id] → for each activity, check if the constrained tool is used.\n"
        "4. If all activities require the tool → Finish[No].\n"
        "5. Otherwise → Finish[Yes, alternative activity]"
    ),
    "C2_temp_constrained_feasibility": (
        "1. Search_Material[product_name] → find the product node.\n"
        "2. Trace_Synthesis_Backbone[material_id] → get the full synthesis chain.\n"
        "3. Get_Synthesis_Conditions[activity_id] → check temperature for each activity.\n"
        "4. Compare all temperatures against the constraint → Finish[Yes/No with explanation]"
    ),
    "C2b_temp_constrained_infeasible": (
        "1. Search_Material[product_name] → find the product node.\n"
        "2. Trace_Synthesis_Backbone[material_id] → get the full synthesis chain.\n"
        "3. Get_Synthesis_Conditions[activity_id] → check temperature for each activity.\n"
        "4. Compare all temperatures against the constraint → Finish[Yes/No with explanation]"
    ),
    "C3_causal_predecessor_step": (
        "1. Search_Activity[activity_description] or Search_Material[product_name] → locate the target.\n"
        "2. Get_Producing_Activity[material_id] → find the producing activity if starting from material.\n"
        "3. Get_Previous_Operations[activity_id] → find the immediately preceding activity.\n"
        "4. Finish[preceding activity name]"
    ),
}

# ── LLM Planning Few-Shot Examples ────────────────────────────────────────
# Each example: question → plan (the model should learn to produce plans like these)
_PLANNING_FEWSHOTS = """\
Example 1:
Question: What is the purity of precursor material 'NaOH'?
Plan: This question asks for a specific attribute (purity) of a material node.
Step 1: Use Search_Material to locate 'NaOH'.
Step 2: Use Get_Material_Properties to extract purity.
Step 3: Use Finish to return the purity value.

Example 2:
Question: Which tools are used in activity 'stirring'?
Plan: This question asks for the tools consumed by a specific activity.
Step 1: Use Search_Activity to locate the 'stirring' activity.
Step 2: Use Get_Inputs to list all input materials and tools.
Step 3: Use Finish to return the tool names.

Example 3:
Question: List the precursor entities required to synthesize final product 'ZnO nanoparticles'.
Plan: This is a full upstream tracing question for a product material.
Step 1: Use Search_Material to locate 'ZnO nanoparticles'.
Step 2: Use Get_All_Precursors to recursively collect all upstream precursors.
Step 3: Use Finish to return the list of precursor names.

Example 4:
Question: Which operations directly generate intermediate entity 'dried sample'?
Plan: This question asks which activities produce a given intermediate material.
Step 1: Use Search_Material to locate 'dried sample'.
Step 2: Use Get_Producing_Activity to find activities that generate it.
Step 3: Use Finish to return the activity names.

Example 5:
Question: Can product 'sintered pellet' be synthesized without using tool 'ball mill'? If yes, provide one alternative activity.
Plan: This is a constrained feasibility question about alternative synthesis paths.
Step 1: Use Search_Material to locate 'sintered pellet'.
Step 2: Use Get_Producing_Activity to find all producing activities.
Step 3: For each activity, use Get_Inputs to check if 'ball mill' is used.
Step 4: If an alternative activity exists without the constrained tool, use Finish to return it. Otherwise, Finish with No.

Example 6:
Question: Can product 'annealed film' be synthesized under temperature <= 500 K?
Plan: This is a temperature-constrained feasibility question.
Step 1: Use Search_Material to locate 'annealed film'.
Step 2: Use Trace_Synthesis_Backbone to get the full synthesis chain of activities.
Step 3: For each activity in the chain, use Get_Synthesis_Conditions to check the temperature.
Step 4: Compare all temperatures against 500 K and use Finish to answer Yes or No.

Example 7:
Question: When synthesizing product 'calcined powder', which activity should be executed immediately before activity 'Calcine at 600 C'?
Plan: This is a causal predecessor question about activity ordering.
Step 1: Use Search_Activity to locate 'Calcine at 600 C'.
Step 2: Use Get_Previous_Operations to find the immediately preceding activity.
Step 3: Use Finish to return the preceding activity name.
"""

# ── Prompt template for LLM planning phase ────────────────────────────────
_PLANNING_INSTRUCTION = (
    "You are an expert in materials science knowledge graphs. "
    "Given a question, create a step-by-step plan describing which graph tools to call and in what order. "
    "Do NOT execute the plan yet — only output the plan.\n\n"
    "Available tools:\n{tool_instructions}\n\n"
    "Here are some examples of good plans:\n{planning_examples}\n"
    "(END OF EXAMPLES)\n\n"
    "Definition of the graph: {graph_definition}\n\n"
    "Question: {question}\n"
    "Plan:"
)

PLANNING_PROMPT = SimplePrompt(
    system_template=(
        "You are an expert AI assistant specializing in materials science and chemical synthesis. "
        "Your task is to analyze a question and produce a concise step-by-step plan "
        "for answering it using graph query tools. Output ONLY the plan, not the execution."
    ),
    human_template=_PLANNING_INSTRUCTION,
)


def get_plan_for_task(task_type: str) -> str:
    """Return the rule-based tool plan for a known task type, or empty string."""
    return TASK_TOOL_PLANS.get(task_type, "")


def get_system_message(dataset: str, tool_mode: str = "material") -> str:
    """Return appropriate system message.

    tool_mode:
      'material' – domain-aware message for mat synthesis (default for mat datasets)
      'generic'  – generic assistant message (ablation: no domain knowledge)
    """
    if dataset in ("matprov", "matsyn25") and tool_mode == "material":
        return _MAT_SYSTEM
    return _GENERIC_SYSTEM


def get_tool_instructions(dataset: str, tool_mode: str = "material") -> str:
    """Return tool instruction block.

    tool_mode:
      'material' – full 20-tool set incl. material-specific tools (default for mat datasets)
      'generic'  – 4 generic tools only (RetrieveNode, NodeFeature, NodeDegree, NeighbourCheck)
    """
    if dataset in ("matprov", "matsyn25") and tool_mode == "material":
        return _MAT_TOOLS
    return _GENERIC_TOOLS
