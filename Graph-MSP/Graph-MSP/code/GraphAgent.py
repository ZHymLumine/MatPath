import re
import string
import os
import json
import time
import logging
from typing import Optional

import torch
from transformers import pipeline, AutoTokenizer, AutoConfig

from graph_prompts import (
    GRAPH_DEFINITION, graph_agent_prompt, graph_agent_prompt_zeroshot,
    get_system_message, get_tool_instructions, MCQ_FINISH_HINT,
    get_plan_for_task, PLANNING_PROMPT, _PLANNING_FEWSHOTS, _MAT_TOOLS,
)
from graph_fewshots import EXAMPLES
from tools import retriever
from tools.mat_graph_funcs import MatGraphFuncs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Supported open-source models (2024+)
HF_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "google/gemma-2-9b-it",
    "allenai/OLMo-2-1124-7B-Instruct",
    # Legacy
    "meta-llama/Llama-2-13b-chat-hf",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
]

GPT_MODELS = ["gpt-3.5-turbo", "gpt-4", "gpt-3.5-turbo-1106",
              "gpt-3.5-turbo-16k", "gpt-4o", "gpt-4o-mini"]

# Material synthesis datasets
MAT_DATASETS = {"matprov", "matsyn25"}


class GraphAgent:
    def __init__(self, args, agent_prompt) -> None:
        self.max_steps = args.max_steps
        self.agent_prompt = agent_prompt
        self.dataset = args.dataset
        self.examples = EXAMPLES[args.ref_dataset]
        self.graph_definition = GRAPH_DEFINITION[args.dataset]
        tool_mode = getattr(args, "tool_mode", "material")
        self.plan_mode = getattr(args, "plan_mode", "none")
        self.system_message = get_system_message(args.dataset, tool_mode)
        self.tool_instructions = get_tool_instructions(args.dataset, tool_mode)

        self.llm_version = args.llm_version
        self._init_llm(args)

        self.load_graph(args.graph_dir)
        # Use the material-synthesis-aware graph tools for mat datasets;
        # fall back to the legacy interface (also exposed by MatGraphFuncs) for others.
        self.graph_funcs = MatGraphFuncs(self.graph)
        self.node_retriever = retriever.Retriever(args, self.graph)

        self.__reset_agent()

    # ── LLM initialisation ────────────────────────────────────────────────────

    def _init_llm(self, args) -> None:
        if self.llm_version in GPT_MODELS:
            import tiktoken
            import openai
            self.llm = openai.OpenAI()   # reads OPENAI_API_KEY from env
            self.enc = tiktoken.encoding_for_model("text-davinci-003")
        elif self.llm_version in HF_MODELS:
            self.enc = AutoTokenizer.from_pretrained(
                self.llm_version, use_auth_token=True
            )
            self.llm = pipeline(
                "text-generation",
                model=self.llm_version,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            raise ValueError(
                f"Unsupported llm_version '{self.llm_version}'. "
                f"Choose from GPT models {GPT_MODELS} or HF models {HF_MODELS}."
            )

    def load_graph(self, graph_dir: str) -> None:
        logger.info("Loading the graph from %s …", graph_dir)
        self.graph = json.load(open(graph_dir))

    # ── Agent loop ────────────────────────────────────────────────────────────

    def run(self, question: str, answer: str, reset: bool = True,
            is_mcq: bool = False, task_type: str = "") -> None:
        if reset:
            self.__reset_agent()
        self.question = question
        self.key = answer
        self.is_mcq = is_mcq
        self._plan_hint = self._generate_plan(question, task_type)
        while not self.is_halted() and not self.is_finished():
            self.step()

    def step(self) -> None:
        # Think
        self.scratchpad += f"\nThought {self.step_n}:"
        self.scratchpad += " " + self.prompt_agent()
        print(self.scratchpad.split("\n")[-1])

        # Act
        self.scratchpad += f"\nAction {self.step_n}:"
        action = self.prompt_agent()
        action = sanitize_action_text(action)
        self.scratchpad += " " + action
        print(self.scratchpad.split("\n")[-1])

        # Observe
        self.scratchpad += f"\nObservation {self.step_n}: "
        if not action or action == "\n":
            self.scratchpad += (
                "Your action is empty. Please take a valid action."
            )
            self.step_n += 1
            return

        action_list = get_action_list(action)
        # One-shot repair: reprompt once when action format is malformed.
        if not action_list:
            self.scratchpad += (
                "Invalid action format. Output exactly one tool call as ToolName[argument], "
                "with no extra text."
            )
            repaired_action = sanitize_action_text(self.prompt_agent())
            if repaired_action:
                self.scratchpad += f" RetryAction: {repaired_action}"
            action_list = get_action_list(repaired_action)

        for tmp_action in action_list:
            try:
                action_type, argument = parse_action(tmp_action)
            except Exception:
                self.scratchpad += "Could not parse action. Please use the exact format ActionName[argument]."
                continue
            self._dispatch(action_type, argument)

        print(self.scratchpad.split("\n")[-1])
        self.step_n += 1

    # ── Action dispatcher ─────────────────────────────────────────────────────

    def _dispatch(self, action_type: str, argument: str) -> None:
        """Route a parsed action to the corresponding graph function."""
        try:
            obs = self._execute(action_type, argument)
        except KeyError as e:
            obs = f"Node or key not found: {e}. Please verify the node ID or argument."
        except ValueError as e:
            obs = f"Invalid argument: {e}."
        except Exception as e:
            obs = f"Unexpected error in {action_type}[{argument}]: {e}."
        self.scratchpad += obs

    def _execute(self, action_type: str, argument: str) -> str:  # noqa: C901
        gf = self.graph_funcs
        nr = self.node_retriever

        # ── Terminal ──────────────────────────────────────────────────────────
        if action_type == "Finish":
            try:
                self.answer = eval(argument)
            except Exception:
                self.answer = argument
            result = "Answer is CORRECT" if self.is_correct() else "Answer is INCORRECT"
            self.finished = True
            return result

        # ── Generic retrieval ─────────────────────────────────────────────────
        elif action_type == "RetrieveNode":
            idd, _ = nr.search_single(argument, topk=1)
            return f"The ID of this retrieval target node is {idd}."

        # ── Type-filtered retrieval (material synthesis) ───────────────────────
        elif action_type == "Search_Material":
            return gf.search_by_type(argument, "material")

        elif action_type == "Search_Tool":
            return gf.search_by_type(argument, "tool")

        elif action_type == "Search_Activity":
            return gf.search_by_type(argument, "activity")

        # ── Generic graph queries (legacy + universal) ─────────────────────────
        elif action_type == "NodeFeature":
            node_id, feature_name = _split2(argument)
            return f"The {feature_name} feature of {node_id}: " + gf.check_nodes(node_id, feature_name) + "."

        elif action_type == "NodeDegree":
            node_id, neighbor_type = _split2(argument)
            return f"The {neighbor_type} neighbor degree of {node_id}: " + gf.check_degree(node_id, neighbor_type) + "."

        elif action_type == "NeighbourCheck":
            node_id, neighbor_type = _split2(argument)
            return (f"The {neighbor_type} neighbors of {node_id}: "
                    + gf.check_neighbours(node_id, neighbor_type) + ".")

        # ── Material synthesis – structured feature extraction ─────────────────
        elif action_type == "Get_Material_Properties":
            return gf.get_material_properties(argument.strip())

        elif action_type == "Get_Synthesis_Conditions":
            return gf.get_synthesis_conditions(argument.strip())

        elif action_type == "Check_Condition_Conflict":
            node_a, node_b = _split2(argument)
            return gf.check_condition_conflict(node_a, node_b)

        # ── Material synthesis – direction-aware topology ──────────────────────
        elif action_type == "Get_Inputs":
            return gf.get_inputs(argument.strip())

        elif action_type == "Get_Outputs":
            return gf.get_outputs(argument.strip())

        elif action_type == "Get_Producing_Activity":
            return gf.get_producing_activity(argument.strip())

        elif action_type == "Get_Consuming_Activities":
            return gf.get_consuming_activities(argument.strip())

        # ── Material synthesis – path / multi-hop ─────────────────────────────
        elif action_type == "Get_Next_Operations":
            return gf.get_next_operations(argument.strip())

        elif action_type == "Get_Previous_Operations":
            return gf.get_previous_operations(argument.strip())

        elif action_type == "Get_All_Precursors":
            return gf.get_all_precursors(argument.strip())

        elif action_type == "Trace_Synthesis_Backbone":
            return gf.trace_synthesis_backbone(argument.strip())

        elif action_type == "Count_Inputs":
            parts = [p.strip() for p in argument.split(",")]
            node_id = parts[0]
            input_type = parts[1] if len(parts) > 1 else "all"
            return gf.count_inputs(node_id, input_type)

        else:
            return (
                "Invalid action. Valid actions are: "
                "RetrieveNode, Search_Material, Search_Tool, Search_Activity, "
                "NodeFeature, NodeDegree, NeighbourCheck, "
                "Get_Inputs, Get_Outputs, Get_Producing_Activity, Get_Consuming_Activities, "
                "Get_Synthesis_Conditions, Get_Material_Properties, Check_Condition_Conflict, "
                "Get_Next_Operations, Get_Previous_Operations, "
                "Get_All_Precursors, Trace_Synthesis_Backbone, Count_Inputs, Finish."
            )

    # ── LLM prompting ─────────────────────────────────────────────────────────

    def prompt_agent(self) -> str:
        prompt_msgs = self._build_agent_prompt()
        if self.llm_version in GPT_MODELS:
            response = self.llm.chat.completions.create(
                model=self.llm_version,
                messages=[{"role": m.role, "content": m.content} for m in prompt_msgs],
                temperature=0,
                max_tokens=300,
                stop=["\n"],
            )
            return _gpt_format(response)
        else:
            # HuggingFace: take the human message content as the text input
            text = prompt_msgs[-1].content
            out = self.llm(
                text,
                do_sample=False,
                num_return_sequences=1,
                eos_token_id=self.enc.eos_token_id,
                max_new_tokens=128,
                return_full_text=False,
            )
            return _hf_format(out)

    def _generate_plan(self, question: str, task_type: str) -> str:
        """Produce a plan hint string based on plan_mode."""
        if self.plan_mode == "none":
            return ""

        if self.plan_mode == "rule":
            plan = get_plan_for_task(task_type)
            if plan:
                return (
                    "Recommended plan for this question type "
                    f"({task_type}):\n{plan}\n"
                    "Follow this plan. You may adapt if an intermediate step returns empty results.\n\n"
                )
            return ""

        if self.plan_mode == "llm":
            plan_text = self._call_llm_for_plan(question)
            if plan_text:
                return (
                    f"Plan (generated before execution):\n{plan_text}\n"
                    "Follow this plan. You may adapt if an intermediate step returns empty results.\n\n"
                )
            return ""

        return ""

    def _call_llm_for_plan(self, question: str) -> str:
        """Use the LLM to generate a plan before starting the Thought-Action loop."""
        plan_msgs = PLANNING_PROMPT.format_messages(
            tool_instructions=self.tool_instructions,
            planning_examples=_PLANNING_FEWSHOTS,
            graph_definition=self.graph_definition,
            question=question,
        )
        if self.llm_version in GPT_MODELS:
            response = self.llm.chat.completions.create(
                model=self.llm_version,
                messages=[{"role": m.role, "content": m.content} for m in plan_msgs],
                temperature=0,
                max_tokens=300,
                stop=["\n\n"],
            )
            return _gpt_format(response)
        else:
            text = plan_msgs[-1].content
            out = self.llm(
                text,
                do_sample=False,
                num_return_sequences=1,
                eos_token_id=self.enc.eos_token_id,
                max_new_tokens=200,
                return_full_text=False,
            )
            return _hf_format(out)

    def _build_agent_prompt(self):
        mcq_hint = MCQ_FINISH_HINT if getattr(self, "is_mcq", False) else ""
        plan_hint = getattr(self, "_plan_hint", "")
        return self.agent_prompt.format_messages(
            system_message=self.system_message,
            tool_instructions=self.tool_instructions,
            examples=self.examples,
            question=self.question,
            scratchpad=self.scratchpad,
            graph_definition=self.graph_definition,
            mcq_hint=mcq_hint,
            plan_hint=plan_hint,
        )

    # ── State helpers ─────────────────────────────────────────────────────────

    def is_finished(self) -> bool:
        return self.finished

    def is_correct(self) -> bool:
        return EM(self.answer, self.key)

    def is_halted(self) -> bool:
        prompt_text = self._build_agent_prompt()[-1].content
        if self.llm_version in GPT_MODELS:
            token_count = len(self.enc.encode(prompt_text))
        else:
            token_count = len(self.enc.encode(prompt_text))
        return (self.step_n > self.max_steps or token_count > 10_000) and not self.finished

    def __reset_agent(self) -> None:
        self.step_n = 1
        self.answer = ""
        self.finished = False
        self.scratchpad: str = ""
        self.is_mcq: bool = False
        self._plan_hint: str = ""


# ── String utilities ──────────────────────────────────────────────────────────

def _split2(argument: str):
    """Split 'node_id, something' into exactly two trimmed parts."""
    parts = argument.split(",", 1)
    if len(parts) != 2:
        raise ValueError(f"Expected 'node_id, value' but got: '{argument}'")
    return remove_quotes(parts[0].strip()), remove_quotes(parts[1].strip())


def remove_quotes(s: str) -> str:
    if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
        return s[1:-1]
    return s


def split_action_tokens(input_string: str):
    """Extract all ActionName[...] tokens from a string."""
    return re.findall(r'\w+\[.*?\]', input_string)


def get_action_list(string: str):
    if not string:
        return []
    if string.startswith("Finish"):
        return [string]
    return split_action_tokens(string)


def parse_action(string: str):
    m = re.match(r'^(\w+)\[(.*)\]$', string.strip(), re.DOTALL)
    if not m:
        raise ValueError(f"Cannot parse action: '{string}'")
    return m.group(1), m.group(2)


def sanitize_action_text(text: str) -> str:
    """Normalize common malformed action outputs from LLMs."""
    s = (text or "").strip()
    if not s:
        return s

    # Keep first line only; action should be a single tool call.
    s = s.splitlines()[0].strip()

    # Remove wrappers and leading labels like "Action 3:".
    s = s.strip("`").strip()
    s = re.sub(r'^\s*Action\s*\d+\s*:\s*', '', s, flags=re.IGNORECASE)

    # Convert Tool(arg) -> Tool[arg] for better compatibility.
    m = re.match(r'^(\w+)\((.*)\)$', s)
    if m:
        s = f"{m.group(1)}[{m.group(2)}]"

    # If there are extra words, keep first parseable tool call.
    tokens = split_action_tokens(s)
    if tokens:
        return tokens[0]
    return s


def _gpt_format(response) -> str:
    """Extract text from openai.ChatCompletion response."""
    return response.choices[0].message.content.strip("\n").strip().replace("\n", "")


def _hf_format(step) -> str:
    return step[0]["generated_text"].strip()


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the|usd)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        return "".join(ch for ch in text if ch not in set(string.punctuation))
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def EM(answer, key) -> bool:
    return normalize_answer(str(answer)) == normalize_answer(str(key))
