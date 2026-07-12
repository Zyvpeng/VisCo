from transformers import LlavaForConditionalGeneration 
import torch
from peft import LoraConfig,get_peft_model 
icae =LlavaForConditionalGeneration.from_pretrained("/home/ypzheng/llava15", torch_dtype=torch.float16 , attn_implementation="flash_attention_2", resume_download=True)
num_layers = 32
target_modules = []
for i in range(num_layers):
     target_modules.extend([
        f"language_model.model.layers.{i}.self_attn.q_proj",
        f"language_model.model.layers.{i}.self_attn.k_proj",
        f"language_model.model.layers.{i}.self_attn.v_proj",
        f"language_model.model.layers.{i}.self_attn.o_proj",
        f"language_model.model.layers.{i}.mlp.gate_proj",
        f"language_model.model.layers.{i}.mlp.up_proj",
        f"language_model.model.layers.{i}.mlp.down_proj",
    ])
lora_config  = LoraConfig(
    r=64,   #model_args.lora_r,
    lora_alpha=32,
    lora_dropout=0.05,
    inference_mode=False,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=target_modules

)
print(lora_config)
icae = get_peft_model(icae, lora_config)
print(icae)