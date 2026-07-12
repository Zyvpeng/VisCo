import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import HfArgumentParser

from VisCo.model.visco_llava import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
    VisCo_LLaVA,
)
from VisCo.utils.preprocess import (
    DataCollatorForVLMPadding3,
    instruct_ft_tokenize_llava_fuction_case,
)


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
device = "cuda"

parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()

target_modules = []
for layer_index in range(32):
    target_modules.extend(
        [
            f"language_model.model.layers.{layer_index}.self_attn.q_proj",
            f"language_model.model.layers.{layer_index}.self_attn.k_proj",
            f"language_model.model.layers.{layer_index}.self_attn.v_proj",
            f"language_model.model.layers.{layer_index}.self_attn.o_proj",
        ]
    )

lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    inference_mode=False,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=target_modules,
)

model = VisCo_LLaVA(model_args, training_args, lora_config)
state_dict = torch.load(training_args.output_dir, map_location="cpu")
model.load_state_dict(state_dict, strict=True)
model = model.to(device)
model.eval()

dataset = load_dataset(
    "json",
    data_files="/home/ypzheng/VLM_ICAE/data/case/data.json",
    streaming=True,
)["train"]
dataset = dataset.map(
    instruct_ft_tokenize_llava_fuction_case,
    batched=True,
    batch_size=64,
    fn_kwargs={"model": model},
)
dataloader = DataLoader(
    dataset,
    batch_size=1,
    collate_fn=DataCollatorForVLMPadding3(model.pad_token_id),
)

with torch.no_grad():
    for example in tqdm(dataloader):
        generated_text = model.inference(
            pixel_values=example["pixel_values"],
            img_pad_ids=example["img_pad_ids"],
            left_prompt_ids=example["left_prompt_ids"],
            right_prompt_answer_ids=example["right_prompt_answer_ids"],
        )
        print(f"out:{generated_text}")
