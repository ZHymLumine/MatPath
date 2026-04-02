# MatPath

## Project Overview
MatPath is a toolkit for material synthesis reasoning.
It provides:
- Heterogeneous graph construction from materials process data.
- QA dataset construction (free-form and multiple-choice).
- Evaluation workflows for LLM, LLM-RAG, and Graph-based agents.

### Installation 
```bash
conda create -n matpath python=3.10
conda activate matpath
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Usage
### 1) Build Heterogeneous Graph
```bash
python data_utils/construct_hetero_graph.py
```

### 2) Build QA Dataset (MatProv)
```bash
python data_utils/build_matprov_qa_dataset.py \
  --graph-json graphs/matprov_unified_graph.graphcot.json \
  --output-dir Graph-CoT/data/processed_data/matprov
```

### 3) Build MCQ Dataset (MatProv)
```bash
python data_utils/build_matprov_qa_dataset.py \
  --graph-json graphs/matprov_unified_graph.graphcot.json \
  --output-dir Graph-CoT/data/processed_data/matprov \
  --build-mcq \
  --mcq-choices 4
```

### 4) Build QA Dataset (MatSyn25)
```bash
python data_utils/build_matprov_qa_dataset.py \
  --graph-json graphs/matsyn25_unified_graph.graphcot.json \
  --output-dir Graph-CoT/data/processed_data/matsyn25
```

### 5) Build MCQ Dataset (MatSyn25)
```bash
python data_utils/build_matprov_qa_dataset.py \
  --graph-json graphs/matsyn25_unified_graph.graphcot.json \
  --output-dir Graph-CoT/data/processed_data/matsyn25 \
  --build-mcq \
  --mcq-choices 4
```

## Configuration
| Argument | Description | Example |
|---|---|---|
| `--graph-json` | Input graph file in Graph-CoT JSON format | `graphs/matprov_unified_graph.graphcot.json` |
| `--output-dir` | Output directory for processed dataset | `Graph-CoT/data/processed_data/matprov` |
| `--build-mcq` | Enable multiple-choice data generation | `--build-mcq` |
| `--mcq-choices` | Number of options per MCQ item | `4` |

## Examples
### Example Input Command
```bash
python data_utils/build_matprov_qa_dataset.py \
  --graph-json graphs/matprov_unified_graph.graphcot.json \
  --output-dir Graph-CoT/data/processed_data/matprov \
  --build-mcq \
  --mcq-choices 4
```

### Example Output
```text
Saved dataset to: Graph-CoT/data/processed_data/matprov
{
  "num_samples": 1234,
  "splits": {"train": 987, "dev": 123, "test": 124}
}
```

## Run Graph-MSP
Graph-MSP contains three inference settings:
- Direct LLM (`Graph-MSP/LLM/code/run_llm.py`)
- LLM + retrieval (`Graph-MSP/LLM/code/run_llm_rag.py`)
- Graph-CoT agent (`Graph-MSP/Graph-MSP/code/run.py`)

### Prepare Data Paths
Before running Graph-MSP scripts, make sure these files exist:
- `graphs/matprov_unified_graph.graphcot.json`
- `graphs/matsyn25_unified_graph.graphcot.json`
- `Graph-CoT/data/processed_data/<dataset>/test.json`
- `Graph-CoT/data/processed_data/<dataset>/test_mcq.json`

### A) Run Graph-CoT Agent (recommended)
Use the provided script:

```bash
bash Graph-MSP/Graph-MSP/scripts/run_GraphMSP.sh
```

This script runs multiple variants by `tool_mode` and `plan_mode`, and writes outputs to:

```text
Graph-MSP/Graph-MSP/results/<model>/<dataset>/<tool_mode>_<plan_mode>/
```

To change model, dataset, or variant settings, edit:
- `Graph-MSP/Graph-MSP/scripts/run_GraphMSP.sh`

## Evaluation (eval)
### Run Batch Evaluation Script
```bash
bash Graph-MSP/eval.sh
```

The script evaluates selected result files and saves metrics as:

```text
*_eval.json
```

To change evaluation targets (dataset/model/variant), edit:
- `Graph-MSP/eval.sh`

## Result Files
Typical output structure:

```text
Graph-MSP/
  Graph-MSP/results/<model>/<dataset>/<variant>/
```

Each result JSONL record usually includes:
- `qid`
- `task`
- `question`
- `model_answer`
- `gt_answer`
