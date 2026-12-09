<div align="center">

<img src="assets/ToolLLaMA-logo.png" alt="ToolBench & ToolLLaMA Logo" width="380" />

<h1>🛠️ ToolBench & ToolLLaMA 🤖</h1>

<p>
  <strong>An Open-Source Instruction-Tuning Framework, Benchmark, &amp; Reasoning Engine Empowering LLMs to Master 16,000+ Real-World APIs</strong>
</p>

<p>
  <a href="https://github.com/Yug-dev0/ToolBench"><img src="https://img.shields.io/badge/Maintainer-Yug%20Patel-blue?style=flat-square&logo=github" alt="Maintainer: Yug Patel" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Tools-3%2C451-red?style=flat-square" alt="Tools: 3451" />
  <img src="https://img.shields.io/badge/APIs-16%2C464-red?style=flat-square" alt="APIs: 16464" />
  <img src="https://img.shields.io/badge/Dataset-126K%20Instances-orange?style=flat-square" alt="Dataset Size: 126K" />
  <img src="https://img.shields.io/badge/Real%20API%20Calls-469K-orange?style=flat-square" alt="Total API Calls: 469K" />
  <img src="https://img.shields.io/badge/ToolLLaMA-Released-brightgreen?style=flat-square" alt="ToolLLaMA Released" />
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-dataset--benchmarks">Dataset &amp; Benchmarks</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-tooleval">ToolEval</a> •
  <a href="#-author--contact">Author</a>
</p>

<p>
  <em>Read this in <a href="README_ZH.md">中文 (Chinese)</a> · Maintained by <a href="https://github.com/Yug-dev0">Yug Patel</a> (<a href="mailto:yug.dev04@gmail.com">yug.dev04@gmail.com</a>)</em>
</p>

</div>

---

## 📖 Overview

**ToolBench** (the ToolLLM framework) is an end-to-end, open-source ecosystem for constructing large-scale, high-quality instruction-tuning datasets, training tool-augmented Large Language Models (**ToolLLaMA**), retrieving relevant APIs in open-domain settings (**API Retriever**), executing multi-step reasoning with **DFSDT** (Depth-First Search-based Decision Tree), and automatically evaluating tool-use performance (**ToolEval**).

Instead of relying on synthetic or toy APIs, ToolBench connects LLMs to **16,464 real-world REST APIs across 3,451 tools and 49 categories** sourced from RapidAPI, enabling single-tool and complex multi-tool workflows.

<div align="center">
  <img src="assets/overview.png" alt="ToolBench End-to-End Architecture Overview" width="820" />
  <p><em>End-to-end pipeline: API Collection → Instruction Generation → DFSDT Solution Path Annotation → ToolLLaMA &amp; API Retriever SFT → Inference &amp; ToolEval</em></p>
</div>

### ✨ Key Features

- **Massive Real-World API Coverage**: 16,464 RESTful APIs across 3,451 tools spanning single-tool (`G1`), intra-category multi-tool (`G2`), and intra-collection multi-tool (`G3`) scenarios.
- **DFSDT Reasoning Engine**: Depth-First Search-based Decision Tree algorithm explores multiple reasoning branches and backtracks from failed API calls—outperforming linear Chain-of-Thought (CoT) and ReACT on complex multi-step tasks.
- **Dense API Retriever**: BERT-based bi-encoder (`sentence-transformers`) retrieves the top-$K$ most relevant APIs dynamically for open-domain queries.
- **ToolLLaMA Fine-Tuning (Full SFT &amp; LoRA)**: Built on LLaMA-7B with rotary position embedding condensation supporting up to **8,192 context length**, trained with FSDP or DeepSpeed ZeRO.
- **Custom API &amp; Web UI Support**: Plug in your own local Python APIs (`--api_customization`) or serve predictions through the built-in Flask streaming server and Chatbot UI.
- **ToolEval Automatic Evaluator**: Reproducible Pass Rate and pairwise Win Rate evaluation achieving **87.1%** (pass rate) and **80.3%** (win rate) agreement with human annotators, plus an interactive [Leaderboard Dashboard](docs/index.html).

---

## 🧠 How It Works

### 1. API Collection &amp; Instruction Generation

ToolBench organizes RapidAPI tools into a 3-tier hierarchy (**Category/Collection → Tool → API Endpoint**) with full parameter schemas, code snippets, and example responses. Instructions are synthesized across three generalization tiers (`G1`, `G2`, `G3`).

<div align="center">
  <img src="assets/instructiongeneration.png" alt="RapidAPI Hierarchy and Instruction Generation" width="820" />
  <p><em>Hierarchy of collected RapidAPI endpoints and single/multi-tool instruction generation</em></p>
</div>

### 2. DFSDT vs. CoT / ReACT Annotation

Traditional linear reasoning (CoT / ReACT) fails permanently when an API returns an error or dead end. **DFSDT** expands a search tree of `Thought → Action → Action Input → Observation` nodes, allowing the agent to backtrack, try alternative APIs/arguments, and reach `Finish` with higher success rates.

<div align="center">
  <img src="assets/answer_anno.png" alt="DFSDT vs CoT/ReACT Reasoning Tree" width="820" />
  <p><em>Comparison of linear CoT/ReACT chains vs. DFSDT branching &amp; backtracking</em></p>
</div>

### 3. Benchmark Comparison

<div align="center">
  <img src="assets/comparison.png" alt="Comparison with Existing Tool Benchmarks" width="820" />
  <p><em>ToolBench compared against APIBench, API-Bank, ToolAlpaca, and T-Bench</em></p>
</div>

---

## 📊 Dataset &amp; Benchmarks

### Dataset Statistics

| Tool Nums | API Nums | Instance Nums | Real API Calls | Avg. Reasoning Traces |
|:---:|:---:|:---:|:---:|:---:|
| **3,451** | **16,464** | **126,486** | **469,585** | **4.0** |

### Model Performance

With DFSDT, **ToolLLaMA-7B** matches and even rivals ChatGPT (`gpt-3.5-turbo-16k`) on Pass Rate and Win Rate across all 6 evaluation subsets (`G1-Inst`, `G1-Tool`, `G1-Cate`, `G2-Inst`, `G2-Cate`, `G3-Inst`):

<div align="center">
  <img src="assets/performance.png" alt="Model Pass Rate vs Win Rate Performance" width="460" />
  <p><em>Pass Rate vs. Win Rate across models and reasoning strategies (ReACT vs. DFSDT)</em></p>
</div>

<details>
<summary><strong>📈 Click to view full Pass Rate &amp; Win Rate tables</strong></summary>

#### Pass Rate (%)

| Method | Model | I1-Inst. | I1-Tool | I1-Cate. | I2-Inst. | I2-Cate. | I3-Inst. | Average |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ReACT | Claude-2 | 5.5 | 3.5 | 5.5 | 6.0 | 6.0 | 14.0 | 6.8 |
| ReACT | Text-Davinci-003 | 12.0 | 20.0 | 20.0 | 8.5 | 14.5 | 24.0 | 16.5 |
| ReACT | ChatGPT | 41.5 | 44.0 | 44.5 | 42.5 | 46.5 | 22.0 | 40.2 |
| ReACT | ToolLLaMA | 25.0 | 29.0 | 33.0 | 30.5 | 31.5 | 25.0 | 29.0 |
| ReACT | GPT-4 | 53.5 | 50.0 | 53.5 | 67.0 | 72.0 | 47.0 | 57.2 |
| DFSDT | Claude-2 | 20.5 | 31.0 | 18.5 | 17.0 | 20.5 | 28.0 | 22.6 |
| DFSDT | Text-Davinci-003 | 43.5 | 44.0 | 46.0 | 37.0 | 42.0 | 46.0 | 43.1 |
| DFSDT | ChatGPT | 54.5 | 65.0 | 60.5 | 75.0 | 71.5 | 62.0 | 64.8 |
| DFSDT | ToolLLaMA | 57.0 | 61.0 | 62.0 | 77.0 | 77.0 | 66.0 | 66.7 |
| DFSDT | ToolLLaMA-Retriever | **64.0** | 64.0 | 60.5 | **81.5** | 68.5 | 65.0 | 67.3 |
| DFSDT | GPT-4 | 60.0 | **71.5** | **67.0** | 79.5 | **77.5** | **71.0** | **71.1** |

#### Win Rate (%) vs. ChatGPT-ReACT

| Method | Model | I1-Inst. | I1-Tool | I1-Cate. | I2-Inst. | I2-Cate. | I3-Inst. | Average |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ReACT | Claude-2 | 31.0 | 27.8 | 33.8 | 35.0 | 31.5 | 47.5 | 34.4 |
| ReACT | Text-Davinci-003 | 28.5 | 35.3 | 31.0 | 29.8 | 29.8 | 45.0 | 33.2 |
| ReACT | ToolLLaMA | 45.0 | 42.0 | 47.5 | 50.8 | 41.8 | 55.0 | 47.0 |
| ReACT | GPT-4 | 60.0 | 58.8 | 63.5 | 65.8 | 60.3 | 78.0 | 64.4 |
| DFSDT | Claude-2 | 38.0 | 44.3 | 43.3 | 36.8 | 33.5 | 65.0 | 43.5 |
| DFSDT | Text-Davinci-003 | 40.3 | 43.8 | 46.8 | 40.5 | 43.3 | 63.0 | 46.3 |
| DFSDT | ChatGPT | 60.5 | 62.0 | 57.3 | 72.0 | **64.8** | 69.0 | 64.3 |
| DFSDT | ToolLLaMA | 55.0 | 55.3 | 54.5 | 68.5 | 58.0 | 69.0 | 60.0 |
| DFSDT | ToolLLaMA-Retriever | 62.3 | 59.0 | 55.0 | 68.5 | 60.8 | 73.0 | 63.1 |
| DFSDT | GPT-4 | **67.5** | **67.8** | **66.5** | **73.3** | 63.3 | **84.0** | **70.4** |

</details>

### 🎥 Demo

- Watch the interactive Web UI + ToolLLaMA demo included in [`assets/toolbench-demo.mp4`](assets/toolbench-demo.mp4).

---

## 📁 Project Structure

```text
ToolBench/
├── assets/                   # Architecture diagrams, benchmark charts, logo & demo video
├── data_example/             # Sample G1/G2/G3 queries, DFSDT answers, and tool definitions
├── docs/                     # Interactive ToolEval Leaderboard web page (docs/index.html)
├── ds_configs/               # DeepSpeed ZeRO Stage 2 & Stage 3 training configs
├── preprocess/               # Data preprocessing for ToolLLaMA SFT & API Retriever
├── scripts/                  # Ready-to-run bash scripts for preprocessing, training & inference
├── toolbench/
│   ├── inference/            # QA pipelines, DFSDT/CoT search, LLM wrappers, Flask server
│   ├── model/                # Model adapters, LoRA delta utilities & compression
│   ├── retrieval/            # Dense API retriever training & evaluation
│   ├── tooleval/             # Automated Pass Rate & Win Rate evaluation suite
│   ├── train/                # Full & LoRA fine-tuning with 8K RoPE context scaling
│   ├── tool_conversation.py  # Conversation templates for ToolLLaMA
│   └── utils.py              # Standardization, RoPE condensation & retrieval helpers
├── requirements.txt          # Full environment dependencies
└── LICENSE                   # Apache License 2.0
```

---

## 🤖 Pre-trained Models &amp; Data

- **Models (HuggingFace)**:
  - [ToolLLaMA-2-7b-v2](https://huggingface.co/ToolBench/ToolLLaMA-2-7b-v2) (latest v2 full-parameter model)
  - [ToolLLaMA-7b-v1](https://huggingface.co/ToolBench/ToolLLaMA-7b-v1) &amp; [ToolLLaMA-7b-LoRA-v1](https://huggingface.co/ToolBench/ToolLLaMA-7b-LoRA-v1)
  - [ToolBench_IR_bert_based_uncased](https://huggingface.co/ToolBench/ToolBench_IR_bert_based_uncased) (Dense API Retriever)
- **Full Dataset**: Available via [Google Drive](https://drive.google.com/drive/folders/1TysbSWYpP8EioFu9xPJtpbJZMLLmwAmL?usp=drive_link) or [Tsinghua Cloud](https://cloud.tsinghua.edu.cn/f/c9e50625743b40bfbe10/). Place the extracted `data/` directory at the repository root. *(Sample data is already included in `data_example/` for immediate local testing.)*

---

## ⚙️ Installation

### Option A: Local / macOS / CPU Setup (with `uv` &amp; Python 3.11)

```bash
git clone https://github.com/Yug-dev0/ToolBench.git
cd ToolBench

uv venv .venv --python 3.11
source .venv/bin/activate

uv pip install -r requirements.txt
```

### Option B: Standard `pip` Setup (Linux + CUDA / CPU)

```bash
git clone https://github.com/Yug-dev0/ToolBench.git
cd ToolBench

pip install -r requirements.txt
```

> **Note:** Both `openai==0.28.1` (legacy) and `openai>=1.0` are supported automatically by the built-in OpenAI compatibility layer, and `bitsandbytes` / `deepspeed` are gated to Linux automatically.

For **ToolEval only**:

```bash
pip install -r toolbench/tooleval/requirements.txt
```

---

## 🚀 Usage

### 1. Quick Local Verification (No GPU or API Key Required)

Run the automated smoke test suite or execute preprocessing and ToolEval conversion directly on `data_example/`:

```bash
export PYTHONPATH=./
pytest -v

# Preprocess DFSDT solution trees into ToolLLaMA SFT format
python preprocess/preprocess_toolllama_data.py \
    --tool_data_dir data_example/answer/G1_answer \
    --method DFS_woFilter_w2 \
    --output_file g1_preprocessed.json

# Convert raw DFSDT outputs to ToolEval evaluation format
cd toolbench/tooleval
python convert_to_answer_format.py \
    --answer_dir ../../data_example/answer/G1_answer \
    --method DFS_woFilter_w2 \
    --output g1_converted.json
```

### 2. Training the API Retriever

```bash
export PYTHONPATH=./
python preprocess/preprocess_retriever_data.py \
    --query_file data/instruction/G1_query.json \
    --index_file data/test_query_ids/G1_instruction_test_query_ids.json \
    --dataset_name G1 \
    --output_dir data/retrieval/G1

python toolbench/retrieval/train.py \
    --data_path data/retrieval/G1/ \
    --model_name bert-base-uncased \
    --output_path retrieval_model \
    --num_epochs 5 \
    --train_batch_size 32 \
    --learning_rate 2e-5 \
    --warmup_steps 500 \
    --max_seq_length 256
```

### 3. Fine-Tuning ToolLLaMA (Full FSDP &amp; LoRA)

<details>
<summary><strong>Click to expand Full SFT &amp; LoRA training commands</strong></summary>

#### Full Fine-Tuning (2 × A100 80GB)
```bash
export PYTHONPATH=./
torchrun --nproc_per_node=2 --master_port=20001 toolbench/train/train_mem.py \
    --model_name_or_path huggyllama/llama-7b \
    --data_path data/toolllama_G123_dfs_train.json \
    --eval_data_path data/toolllama_G123_dfs_eval.json \
    --conv_template tool-llama-single-round \
    --bf16 True \
    --output_dir toolllama \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "epoch" \
    --prediction_loss_only \
    --save_strategy "epoch" \
    --save_total_limit 8 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.04 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --fsdp "full_shard auto_wrap" \
    --fsdp_transformer_layer_cls_to_wrap 'LlamaDecoderLayer' \
    --tf32 True \
    --source_model_max_length 2048 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --report_to none
```

#### LoRA Fine-Tuning (DeepSpeed ZeRO Stage 2)
```bash
export PYTHONPATH=./
deepspeed --master_port=20001 toolbench/train/train_lora.py \
    --model_name_or_path huggyllama/llama-7b \
    --data_path data/toolllama_G123_dfs_train.json \
    --eval_data_path data/toolllama_G123_dfs_eval.json \
    --conv_template tool-llama-single-round \
    --bf16 True \
    --output_dir toolllama_lora \
    --num_train_epochs 5 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "epoch" \
    --prediction_loss_only \
    --save_strategy "epoch" \
    --save_total_limit 8 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.04 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --source_model_max_length 2048 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --deepspeed ds_configs/stage2.json \
    --report_to none
```

</details>

### 4. Running Inference

#### Closed-Domain with ToolLLaMA / OpenAI / RapidAPI
```bash
export PYTHONPATH=./
export TOOLBENCH_KEY="your_toolbench_key"

python toolbench/inference/qa_pipeline.py \
    --tool_root_dir data/toolenv/tools/ \
    --backbone_model toolllama \
    --model_path ToolBench/ToolLLaMA-2-7b-v2 \
    --max_observation_length 1024 \
    --observ_compress_method truncate \
    --method DFS_woFilter_w2 \
    --input_query_file data/test_instruction/G1_instruction.json \
    --output_answer_file toolllama_dfs_inference_result \
    --toolbench_key $TOOLBENCH_KEY
```

For **OpenAI (`chatgpt_function`)** with your own RapidAPI key:
```bash
export PYTHONPATH=./
python toolbench/inference/qa_pipeline.py \
    --tool_root_dir data/toolenv/tools/ \
    --backbone_model chatgpt_function \
    --openai_key $OPENAI_KEY \
    --max_observation_length 1024 \
    --method DFS_woFilter_w2 \
    --input_query_file data/test_instruction/G1_instruction.json \
    --output_answer_file chatgpt_dfs_inference_result \
    --rapidapi_key $RAPIDAPI_KEY \
    --use_rapidapi_key
```

For **Open-Domain Retrieval + Inference**:
```bash
export PYTHONPATH=./
python toolbench/inference/qa_pipeline_open_domain.py \
    --tool_root_dir data/toolenv/tools/ \
    --corpus_tsv_path data/retrieval/G1/corpus.tsv \
    --retrieval_model_path ToolBench/ToolBench_IR_bert_based_uncased \
    --retrieved_api_nums 5 \
    --backbone_model toolllama \
    --model_path huggyllama/llama-7b \
    --lora \
    --lora_path /path/to/toolllama_lora \
    --max_observation_length 1024 \
    --observ_compress_method truncate \
    --method DFS_woFilter_w2 \
    --input_query_file data/test_instruction/G1_instruction.json \
    --output_answer_file toolllama_open_domain_result \
    --toolbench_key $TOOLBENCH_KEY
```

### 5. Custom API Integration

Add custom local tools by placing a JSON schema (`hello_world.json`) and Python handler (`hello_world/api.py`) under `data/toolenv/tools/Customized/`, then run inference with `--api_customization`:

```bash
export PYTHONPATH=./
python toolbench/inference/qa_pipeline.py \
    --tool_root_dir data/toolenv/tools/ \
    --backbone_model toolllama \
    --model_path ToolBench/ToolLLaMA-2-7b-v2 \
    --max_observation_length 1024 \
    --observ_compress_method truncate \
    --method DFS_woFilter_w2 \
    --input_query_file /path/to/your/query.json \
    --output_answer_file /path/to/output \
    --api_customization
```

### 6. Flask Streaming Server &amp; Web UI

Start the backend server on `http://localhost:5000`:

```bash
export PYTHONPATH=./
python toolbench/inference/toolbench_server.py \
    --tool_root_dir data/toolenv/tools/ \
    --corpus_tsv_path data/retrieval/G1/corpus.tsv \
    --retrieval_model_path /path/to/retrieval_model \
    --retrieved_api_nums 5 \
    --backbone_model toolllama \
    --model_path huggyllama/llama-7b \
    --lora \
    --lora_path /path/to/toolllama_lora \
    --max_observation_length 1024 \
    --method DFS_woFilter_w2 \
    --rapidapi_key $RAPIDAPI_KEY
```

Then POST to `http://localhost:5000/stream`:
```json
{
    "text": "What is the weather in New York today?",
    "top_k": 5,
    "method": "DFS_woFilter_w2"
}
```

---

## 🧪 ToolEval

**ToolEval** automates evaluation across 6 test splits using **Pass Rate** and **Win Rate**:

```bash
cd toolbench/tooleval
export CONVERTED_ANSWER_PATH=../../data/reproduction_data/model_predictions_converted/
export API_POOL_FILE=path/to/openai_keys.json

# 1. Pass Rate
python eval_pass_rate.py \
    --converted_answer_path ${CONVERTED_ANSWER_PATH} \
    --save_path pass_rate_results \
    --reference_model chatgpt_cot \
    --test_ids ../../data/test_ids/ \
    --max_eval_threads 20 \
    --evaluate_times 7

# 2. Win Rate (Preference)
python eval_preference.py \
    --converted_answer_path ${CONVERTED_ANSWER_PATH} \
    --reference_model chatgpt_cot \
    --output_model gpt-4-0613_cot \
    --test_ids ../../data/test_ids/ \
    --save_path preference_results \
    --pass_rate_result_path pass_rate_results \
    --max_eval_threads 20 \
    --use_pass_rate true \
    --evaluate_times 7
```

See [`toolbench/tooleval/README.md`](toolbench/tooleval/README.md) and the interactive [`docs/index.html`](docs/index.html) leaderboard for more details.

---

## 👤 Author &amp; Contact

- **Author / Maintainer:** Yug Patel
- **GitHub:** [@Yug-dev0](https://github.com/Yug-dev0)
- **Email:** [yug.dev04@gmail.com](mailto:yug.dev04@gmail.com)
- **Repository:** [https://github.com/Yug-dev0/ToolBench](https://github.com/Yug-dev0/ToolBench)

---

## 📜 License &amp; Upstream Attribution

This repository is distributed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for full terms.

<details>
<summary><strong>📚 Original Research Papers &amp; Upstream Citations</strong></summary>

If you use the ToolBench dataset, ToolLLaMA, or StableToolBench methodology in academic research, please also cite the original papers:

```bibtex
@misc{qin2023toolllm,
      title={ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs},
      author={Yujia Qin and Shihao Liang and Yining Ye and Kunlun Zhu and Lan Yan and Yaxi Lu and Yankai Lin and Xin Cong and Xiangru Tang and Bill Qian and Sihan Zhao and Runchu Tian and Ruobing Xie and Jie Zhou and Mark Gerstein and Dahai Li and Zhiyuan Liu and Maosong Sun},
      year={2023},
      eprint={2307.16789},
      archivePrefix={arXiv},
      primaryClass={cs.AI}
}

@misc{qin2023tool,
      title={Tool Learning with Foundation Models},
      author={Yujia Qin and Shengding Hu and Yankai Lin and Weize Chen and Ning Ding and Ganqu Cui and Zheni Zeng and Yufei Huang and Chaojun Xiao and Chi Han and Yi Ren Fung and Yusheng Su and Huadong Wang and Cheng Qian and Runchu Tian and Kunlun Zhu and Shihao Liang and Xingyu Shen and Bokai Xu and Zhen Zhang and Yining Ye and Bowen Li and Ziwei Tang and Jing Yi and Yuzhang Zhu and Zhenning Dai and Lan Yan and Xin Cong and Yaxi Lu and Weilin Zhao and Yuxiang Huang and Junxi Yan and Xu Han and Xian Sun and Dahai Li and Jason Phang and Cheng Yang and Tongshuang Wu and Heng Ji and Zhiyuan Liu and Maosong Sun},
      year={2023},
      eprint={2304.08354},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}

@misc{guo2024stabletoolbench,
      title={StableToolBench: Towards Stable Large-Scale Benchmarking on Tool Learning of Large Language Models},
      author={Guo, Zhicheng and Cheng, Sijie and Wang, Hao and Liang, Shihao and Qin, Yujia and Li, Peng and Liu, Zhiyuan and Sun, Maosong and Liu, Yang},
      year={2024},
      eprint={2403.07714},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

</details>
