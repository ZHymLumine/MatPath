import os
import argparse
import datetime
import logging
import warnings

import jsonlines
from tqdm import tqdm

from GraphAgent import GraphAgent, GPT_MODELS, HF_MODELS
from tools.retriever import NODE_TEXT_KEYS
from graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot

warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

ALL_MODELS = GPT_MODELS + HF_MODELS
ALL_DATASETS = list(NODE_TEXT_KEYS.keys())


def parse_args():
    parser = argparse.ArgumentParser(description="Graph-CoT agent runner")
    parser.add_argument("--dataset", type=str, default="matprov",
                        choices=ALL_DATASETS)
    parser.add_argument("--ref_dataset", type=str, default=None,
                        help="Dataset whose few-shot examples to use (defaults to --dataset)")
    parser.add_argument("--path", type=str, required=True,
                        help="Root directory of the dataset (must contain graph.json and data.json)")
    parser.add_argument("--graph_file", type=str, default=None,
                        help="Override path to graph JSON (default: <path>/graph.json)")
    parser.add_argument("--data_file", type=str, default=None,
                        help="Override path to QA data file (default: <path>/data.json)")
    parser.add_argument("--save_file", type=str, required=True)
    parser.add_argument("--openai_api_key", type=str, default="")
    parser.add_argument("--llm_version", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        choices=ALL_MODELS)
    parser.add_argument("--embedder_name", type=str,
                        default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--faiss_gpu", type=bool, default=False)
    parser.add_argument("--embed_cache", type=bool, default=True)
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument(
        "--tool_mode", type=str, default="material",
        choices=["material", "generic"],
        help=(
            "Tool set for material synthesis datasets. "
            "'material': full 20-tool set (default). "
            "'generic': 4 generic tools only (ablation)."
        ),
    )
    parser.add_argument(
        "--plan_mode", type=str, default="none",
        choices=["none", "rule", "llm"],
        help=(
            "Planning strategy before tool execution. "
            "'none': no planning, LLM freely selects tools (default). "
            "'rule': inject a rule-based tool plan derived from the task type. "
            "'llm': let the LLM generate a plan first, then execute it."
        ),
    )
    return parser.parse_args()


def remove_fewshot(prompt_msgs) -> str:
    content = prompt_msgs[-1].content
    if "Here are some examples:" in content and "(END OF EXAMPLES)" in content:
        prefix = content.split("Here are some examples:")[0]
        suffix = content.split("(END OF EXAMPLES)")[1]
        return prefix.strip() + "\n" + suffix.strip()
    return content


def main():
    args = parse_args()

    args.embed_cache_dir = args.path
    args.graph_dir  = args.graph_file or os.path.join(args.path, "graph.json")
    args.data_dir   = args.data_file  or os.path.join(args.path, "data.json")
    args.node_text_keys = NODE_TEXT_KEYS[args.dataset]
    args.ref_dataset    = args.ref_dataset or args.dataset

    if args.openai_api_key:
        os.environ["OPENAI_API_KEY"] = args.openai_api_key

    with open(args.data_dir, "r") as f:
        contents = [item for item in jsonlines.Reader(f)]

    # Prepare output directories
    output_dir = os.path.dirname(args.save_file)
    os.makedirs(output_dir, exist_ok=True)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    agent_prompt = graph_agent_prompt_zeroshot if args.zero_shot else graph_agent_prompt
    agent = GraphAgent(args, agent_prompt)

    correct_logs, incorrect_logs, halted_logs = [], [], []
    generated_text = []

    for i in tqdm(range(len(contents))):
        item = contents[i]
        # MCQ: append choices to the question so the agent sees all options
        question = item["question"]
        if "choices" in item:
            choices_str = "\n".join(
                f"{chr(65+j)}. {c}" for j, c in enumerate(item["choices"])
            )
            question = question + "\n" + choices_str
        gt_answer = item.get("answer", item.get("answer_label", ""))
        task_type = item.get("task", "")
        agent.run(question, gt_answer, is_mcq="choices" in item,
                  task_type=task_type)
        logger.info("GT: %s | Pred: %s", agent.key, agent.answer)

        log = f"Question: {item['question']}\n"
        if args.zero_shot:
            log += agent._build_agent_prompt()[-1].content
        else:
            log += remove_fewshot(agent._build_agent_prompt())
        log += f"\nCorrect answer: {agent.key}\n"

        qid = item.get("qid", str(i))
        with open(os.path.join(logs_dir, f"{qid}.txt"), "w") as f:
            f.write(log)

        if agent.is_correct():
            correct_logs.append(log)
        elif agent.is_halted():
            halted_logs.append(log)
        else:
            incorrect_logs.append(log)

        record = {
            "qid":          qid,
            "task":         item.get("task", ""),
            "question":     item["question"],
            "model_answer": agent.answer,
            "gt_answer":    gt_answer,
        }
        if "choices" in item:
            record["choices"]      = item["choices"]
            record["answer_index"] = item.get("answer_index", -1)
        generated_text.append(record)

    with jsonlines.open(args.save_file, "w") as writer:
        for row in generated_text:
            writer.write(row)

    total = len(contents)
    logger.info(
        "Done. Total: %d | Correct: %d (%.1f%%) | Incorrect: %d | Halted: %d",
        total,
        len(correct_logs), 100 * len(correct_logs) / max(total, 1),
        len(incorrect_logs),
        len(halted_logs),
    )


if __name__ == "__main__":
    main()
