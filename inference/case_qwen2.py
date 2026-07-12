import json
import torch
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
from tqdm import tqdm
from transformers import HfArgumentParser, AutoModelForCausalLM
from peft import LoraConfig
from VisCo.model.visco_qwen2 import VisCo_Qwen2, ModelArguments, DataArguments, TrainingArguments
from VisCo.utils.preprocess import instruct_ft_tokenize_qwen_fuction_v2_case,DataCollatorForVLMPadding2_Case
import sys
from safetensors.torch import load_file
from datasets import  Dataset,load_dataset
from transformers.cache_utils import DynamicCache
# Set the computation device
device = "cuda"
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

# Parse model, data, and training arguments
parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()

# Define Lora configuration
lora_config = LoraConfig(
    r=512,   #model_args.lora_r,
    lora_alpha=32,
    lora_dropout=0.05,
    inference_mode=False,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"] #, "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj
)

# Initialize model and send it to CUDA device
model = VisCo_Qwen2(model_args, training_args, lora_config)
print(model)
memory_size = 18
# Load the fine-tuned checkpoint
print(f"Loading trained checkpoint from {training_args.output_dir}")
# state_dict = load_file(training_args.output_dir)
state_dict = torch.load(training_args.output_dir,map_location="cpu")
model.load_state_dict(state_dict, strict=False) # only load lora and memory token embeddings

model = model.to(device)

# Read the data file
# file_path = "./dev_v2.jsonl"
# lines = None
# with open(file_path, "r") as f:
#     lines = f.readlines()

# Prepare the model for evaluation
max_out_length = 128
model.eval()
MEM_TOKENS = list(range(model.vocab_size, model.vocab_size + memory_size))

train_dataset =  load_dataset("json",data_files='/home/ypzheng/VLM_ICAE/data/case/data.json',streaming=True)['train']
train_dataset = train_dataset.map(instruct_ft_tokenize_qwen_fuction_v2_case, batched=True,batch_size=64, fn_kwargs={"model": model, "mem": MEM_TOKENS})


print(train_dataset)


count = 0
simi_sum = 0

data_collator = DataCollatorForVLMPadding2_Case(model.pad_token_id)
# res_df  = train_dataset.to_pandas()
train_dataset= DataLoader(train_dataset,batch_size=1,collate_fn=data_collator)
res_list = []
TP =0
FP=0
TN=0
FN=0
 

res_dict = {}
with torch.no_grad():
    for i,example in enumerate(tqdm(train_dataset)):
        input = {
            "input_ids":example["input_ids"],
            "prompt_answer_ids":example['prompt_answer_ids'],
            "labels":example["labels"],
            "pixel_values":example['pixel_values'],
            "image_grid_thw":example['image_grid_thw'],
            "img_pad_ids":example['img_pad_ids'],
            "left_prompt_ids":example['left_prompt_ids'],
            "right_prompt_answer_ids":example['right_prompt_answer_ids'],
        }
        
        generated_text = model.inference(**input)

        print(f"out:{generated_text}")
        generated_text = generated_text.strip().lower()
        # answer = answers[example['question_id'][0]]["answer"].strip().lower()
        # print(f"ans:{answer}")
        
