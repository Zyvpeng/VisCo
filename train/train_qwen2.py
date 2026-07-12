import os
import sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import transformers
from peft import (
    LoraConfig,
)
from datasets import load_dataset,concatenate_datasets
import torch
from VisCo.model.visco_qwen2 import VisCo_Qwen2, ModelArguments, DataArguments, TrainingArguments

from VisCo.utils.preprocess import instruct_ft_tokenize_qwen_fuction_v2, DataCollatorForVLMPadding2, train_model
from datasets import Dataset

parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()
training_args.per_device_train_batch_size=1 #需要能被gpu数整除
training_args.per_device_eval_batch_size=8#需要等于gpu数
training_args.gradient_accumulation_steps=1
# training_args.dataloader_pin_memory=False,
training_args.logging_steps= 100
# training_args.do_eval=True
training_args.save_steps = 10
training_args.bf16=True

training_args.learning_rate=5e-5
training_args.num_train_epochs=1 
training_args.save_safetensors=False
training_args.eval_strategy = "steps"
training_args.eval_steps = 500000000
# # # training_args.eval_do_concat_batches=False
training_args.eval_on_start=True
training_args.dataloader_num_workers=4
training_args.report_to=["tensorboard"]

d =  load_dataset("json",data_files="/home/ypzheng/llavaft665k/llava_v1_5_mix665k_new.json")['train'] 
start_train = 96
end = ((len(d)-start_train)//(training_args.per_device_train_batch_size*training_args.dataloader_num_workers))*(training_args.per_device_train_batch_size*training_args.dataloader_num_workers)+start_train
# ddp下 len(train_dataset)需要能够被总batchsize数整除
train_dataset = d.select(range(start_train,end))
# eval dataset也需要满足
eval_dataset = d.select(range(0+500000,start_train+500000))
assert len(train_dataset)%training_args.per_device_train_batch_size==0,(
    f"{len(train_dataset)}需要被{training_args.per_device_train_batch_size}整除"
)
print(len(train_dataset))
print(len(d))
print(end)
# 624144
# 624253
# 624240

# 丢掉几个step，保证不会报数据不齐的错误
training_args.max_steps = (len(train_dataset) // (training_args.per_device_train_batch_size)) // training_args.gradient_accumulation_steps * training_args.num_train_epochs 
# training_args.max_steps = 100
training_args.split_batches=True
training_args.dataloader_drop_last=True   #只在单卡时候有效，多卡时候max_steps是手动设置的


lora_config = LoraConfig(
    r=512,   #model_args.lora_r,
    lora_alpha=32,
    lora_dropout=0.05,
    inference_mode=False,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"] # , "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
)
 
memory_size = training_args.fixed_mem_size


print(training_args)
print("Loading dataset...")


model = VisCo_Qwen2(model_args, training_args, lora_config)
MEM_TOKENS = list(range(model.vocab_size, model.vocab_size + memory_size))
data_list = []
# for i in range(10):
#     data_list.append(Dataset.load_from_disk(f'/root/autodl-tmp/vlm_compress/icae/code/icae_v2/utils/GQA500000/batch_{i}'))
# d = concatenate_datasets(data_list)
# d = Dataset.load_from_disk('/root/autodl-tmp/vlm_compress/icae/code/icae_v2/data/ft_llava_1.5')


# train_dataset = load_dataset("merve/vqav2-small")['validation'].select(range(1000,20000))
# eval_dataset = load_dataset("merves/vqav2-small")['validation'].select(range(0,100))
# train_dataset = Dataset.from_json("/root/autodl-tmp/vlm_compress/icae/code/icae_v2/data/finetune/data_vl.json")
# eval_dataset = Dataset.from_json("/root/autodl-tmp/vlm_compress/icae/code/icae_v2/data/finetune/data_vl.json")
# 设置为和每个gpu的batchsize一致
train_dataset = train_dataset.to_iterable_dataset(num_shards=1)
#每个epoch，trainer都会调用set epoch，使seed变为seed+epoch，打乱数据
train_dataset.shuffle(seed=42,buffer_size=50000)
eval_dataset = eval_dataset.to_iterable_dataset(num_shards=1)
# print(train_dataset)
train_dataset = train_dataset.map(instruct_ft_tokenize_qwen_fuction_v2, batched=True, batch_size=16, fn_kwargs={"model": model, "mem": MEM_TOKENS})
eval_dataset = eval_dataset.map(instruct_ft_tokenize_qwen_fuction_v2, batched=True, batch_size=64, fn_kwargs={"model": model, "mem": MEM_TOKENS})
data_collator = DataCollatorForVLMPadding2(model.pad_token_id)

if __name__ =='__main__':
    # torch.multiprocessing.set_start_method('spawn', force=True)
    train_model(model, train_dataset, eval_dataset, training_args,data_collator)
