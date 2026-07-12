
<div align="center">

# 🚀 VisCo: Leveraging Large Language Models as Intrinsic Encoders for Visual Token Compression

### [ACM Multimedia 2026]

<p align="center">
  <a href="https://github.com/Zyvpeng">Yupeng Zheng</a><sup>*</sup>,
  <a href="https://github.com/Jacky-hate">Kai Zou</a><sup>*</sup>,
  <a href="https://scholar.google.com/citations?user=kReWULQAAAAJ&hl=en&oi=ao">Bin Liu</a><sup>†</sup>,
  <a href="https://scholar.google.com/citations?user=7620QAMAAAAJ&hl=en&oi=ao">Nenghai Yu</a><sup>†</sup>
</p>

<!-- <p align="center">
  <sup>1</sup>University A &nbsp;&nbsp;
  <sup>2</sup>University B
</p> -->

<p align="center">
  <sup>*</sup>Equal contribution &nbsp;&nbsp;
  <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/YOUR_ARXIV_ID">
    <img src="https://img.shields.io/badge/arXiv-YOUR_ARXIV_ID-b31b1b.svg">
  </a>
  <a href="https://your-project-page.github.io">
    <img src="https://img.shields.io/badge/Project-Page-blue">
  </a>
  <a href="https://huggingface.co/YOUR_HF_MODEL">
    <img src="https://img.shields.io/badge/🤗%20Model-HuggingFace-yellow">
  </a>
  <a href="https://github.com/YOUR_USERNAME/YOUR_REPO/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache--2.0-green">
  </a>
  <a href="https://github.com/YOUR_USERNAME/YOUR_REPO">
    <img src="https://img.shields.io/github/stars/YOUR_USERNAME/YOUR_REPO?style=social">
  </a>
</p>

<p align="center">
  <strong>
    Compress hundreds of visual tokens into only a few memory tokens while preserving multimodal understanding.
  </strong>
</p>

</div>

---

<!-- <p align="center">
  <img src="assets/teaser.png" width="95%">
</p> -->

## 🔥 Highlights

- **Extreme visual token compression.** VisCo compresses hundreds of visual tokens into as few as **N tokens** while maintaining strong multimodal performance.
- **Layer-wise visual memory.** Instead of directly discarding visual information, VisCo progressively aggregates visual representations into compact memory tokens.
- **Efficient multi-turn inference.** The compressed visual memory can be reused during decoding, reducing redundant visual-token computation.
- **Strong generalization.** VisCo supports multiple VLM backbones and performs consistently across general VQA, OCR and fine-grained visual understanding benchmarks.

> **TL;DR:** VisCo converts long visual-token sequences into compact layer-wise memory, significantly reducing multimodal inference cost while retaining essential visual information.

---

## 📰 News

- **[2026-XX-XX]** Training and evaluation code released.
- **[2026-XX-XX]** Model checkpoints released on Hugging Face.
- **[2026-XX-XX]** VisCo was accepted by **ACM Multimedia 2026**.
- **[2026-XX-XX]** Paper released on arXiv.

---

## 📖 Introduction

Multimodal large language models usually represent an image using hundreds or even thousands of visual tokens.  
Although these tokens provide detailed visual information, they also introduce substantial computational and memory overhead during language decoding.

We introduce **VisCo**, a visual-token compression framework that:

1. introduces a small number of learnable memory tokens into the vision encoder;
2. progressively aggregates visual information into these memory tokens;
3. stores layer-wise memory key-value representations;
4. replaces the original visual-token sequence with compact memory prefixes during language decoding.

As a result, VisCo substantially reduces the number of visual tokens processed by the language model while preserving strong visual understanding ability.

---

## 🧠 Method

<!-- <p align="center">
  <img src="assets/method.png" width="95%">
</p> -->

VisCo consists of two main components:

### 1. Visual Memory Aggregation

A small set of memory tokens is inserted into the vision encoder.  
These memory tokens interact with the original image tokens and progressively collect visual information across encoder layers.

### 2. Layer-wise Memory Injection

The memory representations from different encoder layers are converted into compact key-value prefixes and injected into the corresponding language-model layers.

Compared with directly pruning visual tokens, VisCo preserves information through learnable aggregation and layer-wise visual memory.

---

## 📊 Main Results

### Performance under Different Token Budgets

| Method | Visual Tokens | Benchmark 1 | Benchmark 2 | Benchmark 3 | Average |
|:--|--:|--:|--:|--:|--:|
| Original VLM | 576 | 00.0 | 00.0 | 00.0 | 00.0 |
| FastV | 64 | 00.0 | 00.0 | 00.0 | 00.0 |
| VisionZip | 32 | 00.0 | 00.0 | 00.0 | 00.0 |
| **VisCo** | **32** | **00.0** | **00.0** | **00.0** | **00.0** |
| **VisCo** | **8** | **00.0** | **00.0** | **00.0** | **00.0** |
| **VisCo** | **1** | **00.0** | **00.0** | **00.0** | **00.0** |

### Efficiency

| Method | Visual Tokens | TTFT | Peak Memory | Relative Performance |
|:--|--:|--:|--:|--:|
| Original VLM | 576 | 0.00 s | 0.0 GB | 100% |
| Baseline | 64 | 0.00 s | 0.0 GB | 00.0% |
| **VisCo** | **32** | **0.00 s** | **0.0 GB** | **00.0%** |

<!-- <p align="center">
  <img src="assets/results.png" width="90%">
</p> -->

---

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2. Create the Environment

```bash
conda create -n visco python=3.10 -y
conda activate visco
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

For FlashAttention:

```bash
pip install flash-attn --no-build-isolation
```

The code is tested with:

```text
Python      3.10
PyTorch     2.x
CUDA        12.x
Transformers 4.x
```

---

## 🤗 Model Zoo

| Backbone | Memory Tokens | Checkpoint | Config |
|:--|--:|:--:|:--:|
| LLaVA-1.5-7B | 32 | [Download](https://huggingface.co/YOUR_MODEL) | [Config](configs/llava_32.yaml) |
| LLaVA-1.5-7B | 1 | [Download](https://huggingface.co/YOUR_MODEL) | [Config](configs/llava_1.yaml) |
| Qwen2-VL-2B | 18 | [Download](https://huggingface.co/YOUR_MODEL) | [Config](configs/qwen2vl_18.yaml) |
| Qwen2-VL-7B | 36 | [Download](https://huggingface.co/YOUR_MODEL) | [Config](configs/qwen2vl_36.yaml) |

---

## ⚡ Quick Start

### Run Inference

```bash
python inference.py \
    --model-path YOUR_MODEL_PATH \
    --image-path assets/example.jpg \
    --prompt "Describe the image in detail." \
    --num-memory-tokens 32
```

Example output:

```text
The image shows ...
```

### Python Usage

```python
from visco import load_model, VisCoProcessor

model, tokenizer, image_processor = load_model(
    model_path="YOUR_MODEL_PATH",
    num_memory_tokens=32,
)

processor = VisCoProcessor(
    tokenizer=tokenizer,
    image_processor=image_processor,
)

response = model.generate_response(
    image="assets/example.jpg",
    prompt="Describe the image in detail.",
)

print(response)
```

---

## 🚂 Training

### Prepare Training Data

Organize the training data as follows:

```text
data/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
└── annotations/
    └── train.json
```

Each training sample should follow this format:

```json
{
  "image": "images/000001.jpg",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nDescribe the image."
    },
    {
      "from": "gpt",
      "value": "The image shows ..."
    }
  ]
}
```

### Start Training

```bash
bash scripts/train_visco.sh
```

Or:

```bash
torchrun \
    --nproc_per_node=8 \
    train.py \
    --config configs/visco_llava.yaml \
    --num-memory-tokens 32 \
    --output-dir outputs/visco-32
```

Only the following parameters are updated by default:

- visual memory tokens;
- memory projection layers;
- LoRA parameters.

The vision encoder and language-model backbone remain frozen.

---

## 🧪 Evaluation

### General Multimodal Benchmarks

```bash
bash scripts/eval_general.sh \
    checkpoints/visco-32
```

### OCR and Fine-Grained Benchmarks

```bash
bash scripts/eval_ocr.sh \
    checkpoints/visco-32
```

### Efficiency Benchmark

```bash
python benchmarks/profile_inference.py \
    --model-path checkpoints/visco-32 \
    --num-memory-tokens 32 \
    --output-length 512
```

The evaluation results will be saved to:

```text
outputs/evaluation/
├── benchmark_results.json
├── latency_results.json
└── memory_results.json
```

---

## 📁 Repository Structure

```text
VisCo/
├── assets/                 # README figures and examples
├── configs/                # Training and evaluation configurations
├── data/                   # Data preparation scripts
├── scripts/                # Training and evaluation shell scripts
├── visco/
│   ├── models/             # VisCo model implementation
│   ├── memory/             # Memory-token modules
│   ├── trainer/            # Training logic
│   └── evaluation/         # Benchmark evaluation
├── benchmarks/             # Latency and memory profiling
├── inference.py            # Inference entry
├── train.py                # Training entry
├── requirements.txt
└── README.md
```

---

## ✅ TODO

- [x] Release the paper.
- [x] Release inference code.
- [ ] Release model checkpoints.
- [ ] Release training code.
- [ ] Release evaluation scripts.
- [ ] Support additional VLM backbones.
- [ ] Release the project page.

---

## 📌 Citation

If you find this project useful for your research, please consider giving us a star ⭐ and citing our paper:

```bibtex
@inproceedings{yourname2026visco,
  title     = {VisCo: Visual Token Compression for Efficient Multimodal Large Language Models},
  author    = {Author One and Author Two and Author Three and Author Four},
  booktitle = {Proceedings of the ACM International Conference on Multimedia},
  year      = {2026}
}
```

---

## 🙏 Acknowledgements

This project is built upon several excellent open-source projects, including:

- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)

We sincerely thank the authors and contributors for their valuable work.

---

## 📄 License

This repository is released under the [Apache License 2.0](LICENSE).

The model checkpoints may be subject to the licenses of their corresponding base models.

---

## 📧 Contact

For questions or discussions, please open a GitHub issue or contact:

```text
your-email@example.com
```

