import json
import torch
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from tqdm import tqdm
from transformers import HfArgumentParser, AutoModelForCausalLM
from peft import LoraConfig
from VisCo.model.visco_qwen2 import VisCo_Qwen2, ModelArguments, DataArguments, TrainingArguments
from VisCo.utils.preprocess import instruct_ft_tokenize_qwen_fuction_v3,DataCollatorForVLMPadding2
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
# train_dataset = Dataset.from_json("/root/autodl-tmp/vlm_compress/icae/code/icae_v2/data/finetune/ft_test.json")
# train_dataset = load_dataset("merve/vqav2-small")['validation']
# train_dataset = train_dataset.select(range(0,1000))

# train_dataset = load_dataset("lmms-lab/MME")['test']
# train_dataset = load_dataset("lmms-lab/MMVet")['test']
# train_dataset = load_dataset("csv",data_files="/root/autodl-tmp/vlm_compress/icae/code/icae_v2/data/mmbench_test_en_20231003.tsv",delimiter="\t")['train']

train_dataset = load_dataset("lmms-lab/MME")['test']
category = {}
res = {}
for _ in train_dataset:

    if _['category'] in category:
        category[_['category']] += 1 
    else:
        category[_['category']] =1
        res[_['category']] = []
train_dataset = load_dataset("lmms-lab/MME")['test']
train_dataset = train_dataset.to_iterable_dataset()
train_dataset = train_dataset.map(instruct_ft_tokenize_qwen_fuction_v3, batched=True,batch_size=64, fn_kwargs={"model": model, "mem": MEM_TOKENS})
print(train_dataset)
import time


count = 0

data_collator = DataCollatorForVLMPadding2(model.pad_token_id)
train_dataset= DataLoader(train_dataset,batch_size=1,collate_fn=data_collator)
res_list = []
TP =0
FP=0
TN=0
FN=0
 
from torch.profiler import profile, ProfilerActivity
res_dict = {}
with torch.no_grad():
    for example in tqdm(train_dataset):
        # Tokenize input text
        # print(example)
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
        # torch.cuda.synchronize()  # 开始前同步一次，保证干净
        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        #      with_flops=True) as prof:
        generated_text = model.inference(**input)
        # print(prof.key_averages().table(sort_by="flops", row_limit=10))
        # total_flops = sum([item.flops for item in prof.key_averages()])
        # print(total_flops)
        # torch.cuda.synchronize()  # 开始前同步一次，保证干净
        # peak_mem_bytes = torch.cuda.max_memory_allocated("cuda")
        # peak_mem_MB = peak_mem_bytes / 1024 / 1024
        # print(f"推理过程中最高显存占用: {peak_mem_MB:.2f} MB")
        
        example['answer'] = example['answer'][0].lower()
        generated_text = generated_text.lower()
        print(f"out:{generated_text}")
        if generated_text==example['answer'] or generated_text in example['answer'] or example['answer'] in generated_text:
            count+=1
            res[example['category'][0]].append(True)
            res_list.append(True)
        else:
            res[example['category'][0]].append(False)
            res_list.append(False)
        print(count)
print(count)

print(f"acc:{sum(res_list)}:{len(res_list)}")


# acc+
cc = 0
for i in range(0,len(res_list),2):
    if res_list[i]==True and res_list[i+1]==True:
        cc+=1    
        
print(f"acc++:{cc}:{len(res_list)}")



score = 0
for k,v in category.items():
    acc = sum(res[k])
    acc_plus = 0
    for i in range(0,v,2):
        if res[k][i]==True and res[k][i+1]==True:
            acc_plus+=1
    print(f"{k}: acc{100*acc/v}   acc+{100*acc_plus/(v/2)}")
    score+=100*acc/v + 100*acc_plus/(v/2)

print(score)


score = 0
for k,v in category.items():
        acc = sum(res[k])
        acc_plus = 0
        for i in range(0,v,2):
            if res[k][i]==True and res[k][i+1]==True:
                acc_plus+=1
        print(f"{k}: acc{100*acc/v}   acc+{100*acc_plus/(v/2)}")
        if k in ["existence", "count", "position", "color", "posters", "celebrity", "scene", "landmark", "artwork", "OCR"]:
            score+=100*acc/v + 100*acc_plus/(v/2)
print(score)
