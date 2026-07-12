
# ICAE that supports multi span concat

import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, Qwen2VLForConditionalGeneration
import os
import torch
import torch.nn as nn
import random
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass, field
from typing import Optional
from peft import (
    get_peft_model,
)
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from torch.nn.functional import gelu
import math
from safetensors.torch import load_file
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from transformers import AutoProcessor, LlavaForConditionalGeneration
@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="/home/ypzheng/llava15")
    lora_r: int = field(
        default=512,
        metadata={"help": "lora rank"}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "lora dropout"}
    )
    train: bool = field(
        default=True,
        metadata={"help": "if true, the model ckpt will be initialized for training; else, it's for inference"}
    )

@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    debug_data: bool = field(default=False, metadata={"help": "Enable debug dataset to quickly verify the training process"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    split_batches: int= field(default=True)
    model_max_length: int = field(
        default=5120,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    fixed_mem_size: int = field(
        default=32,
        metadata={"help": "Enalbing the fixed mem size."},
    )
    mean_compression_rate: int = field(
        default=2,
        metadata={"help": "Mean compression rate; default=4"},
    )
    min_tokens_for_lm: int = field(
        default=64,
        metadata={"help": "Minimum tokens for lm objective learning"},
    )
    leave_tokens_for_lm: int = field(
        default=8,
        metadata={"help": "Leave some tokens without loss for lm objective"},
    )
    lm_ratio: float = field(
        default=0.0,
        metadata={"help": "Ratio for LM training."},
    )
    add_special_token_for_lm: bool = field(
        default=False,
        metadata={"help": "Add a special token for the prompt of language modeling; default: False"},
    )
    restore_from: str = field(
        default="",
        metadata={"help": "The checkpoint that should be restored from for fine-tuning"}
    )

def print_trainable_parameters(model):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    print(f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}")
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(name, param.shape)


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False


from transformers.cache_utils import DynamicCache



class VisCo_LLaVA(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        print(training_args.bf16)
        self.icae =LlavaForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, attn_implementation="flash_attention_2", resume_download=True)
        # config = AutoConfig.from_pretrained(self.model_name)
        # # 初始化模型（不加载 checkpoint，只创建结构）
        # self.icae = LlavaForConditionalGeneration._from_config(config)

        # # 可选：设置精度
        # self.icae = self.icae.to(
        #     dtype=torch.bfloat16 if training_args.bf16 else torch.float16
        # )
        print(type(self.icae))
        self.training = self.model_args.train    
        
        # if self.training:    # indepedent model for gradient checkpointing
            # self.decoder = Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)

        self.vocab_size = self.icae.config.vocab_size + 1    # [PAD] token
        self.pad_token_id = 32001
    
        # self.pad_token_id = -100
        self.mean_compression_rate = training_args.mean_compression_rate
        # tunable
        self.mem_size = self.training_args.fixed_mem_size
        self.vocab_size_with_mem = self.vocab_size + self.mem_size # so, the mem tokens are in the range [self.vocab_size, self.vocab_size + self.mem_size)

        # special tokens in addition to mem and length tokens
        self.ae_token_id = self.vocab_size_with_mem + 0
        self.lm_token_id = self.vocab_size_with_mem + 1
        self.ft_token_id = self.vocab_size_with_mem + 2

        # self.icae.resize_token_embeddings(self.vocab_size_with_mem + 3) 
        
        # special tokens for qwen2-vl tokenizer
        self.bos_id = 1
        self.eos_id = 2
        print(lora_config)
        print(self.icae.config)
        self.dim = self.icae.config.text_config.hidden_size
        # print_trainable_parameters(self.icae)
        # print(lora_config)
        print(self.icae)
        self.icae = get_peft_model(self.icae, lora_config)
        print(self.icae.config)
        print(self.icae)
        print_trainable_parameters(self.icae)

        
        print(self.vocab_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        model_dtype = next(self.icae.parameters()).dtype 
        print(model_dtype)
        self.memory_token_embed = nn.Parameter(torch.randn(1,self.mem_size,self.dim,dtype=model_dtype).to(device))
        # print(self.memory_token_embed)
        self.memory_token_embed.requires_grad = True
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(training_args.per_device_train_batch_size,1).to('cuda')
        #self.icae.gradient_checkpointing_enable() #111
        #self.icae.enable_input_require_grads() #111
        if self.training:
            self.init()


    def init(self):
        # print_trainable_parameters(self)
        # freeze_model(self.decoder)
        # self.decoder.eval()
        if self.training_args.restore_from is not None and self.training_args.restore_from != "":
            print(f"Loading from the pretrained checkpoint: {self.training_args.restore_from}...")
            # state_dict = load_file(self.training_args.restore_from)
            state_dict = torch.load(self.training_args.restore_from, map_location="cpu")
            print(state_dict)
            self.load_state_dict(state_dict,strict=False)
            print(f"Finished loading from {self.training_args.restore_from}")
        # self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                
        
    def compute_num_segments(self, total_length):
        assert total_length > 0
        num_segments = math.ceil(total_length / (self.mem_size * self.mean_compression_rate))
        return num_segments

# "input_ids": input_ids, "labels": labels, "prompt_answer_ids": prompt_answer_ids
# ,"img_pad_ids":img_pad_ids,"pixel_values":examples['pixel_values'],"image_grid_thw":examples['image_grid_thw']
    def forward(
        self,
        left_prompt_ids:torch.LongTensor = None,
        right_prompt_answer_ids:torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        img_pad_ids: torch.LongTensor  =None,
        pixel_values :torch.LongTensor  =None,
    ):

       
        torch.cuda.empty_cache()
        batch_size = left_prompt_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        # print(left_prompt_ids.shape)
        left_prompt_embs = self.icae.get_base_model().get_input_embeddings()(left_prompt_ids)

        right_prompt_answer_embs = self.icae.get_base_model().get_input_embeddings()(right_prompt_answer_ids)
#11111       

        inputs_embeds = self.icae.get_base_model().get_input_embeddings()(img_pad_ids)
        image_features = self.icae.get_base_model().get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=-2,
                vision_feature_select_strategy="default",
            )
        image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
        special_image_mask = (
                (img_pad_ids == self.icae.get_base_model().config.image_token_index)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
        # print(11111111)
        # print(self.icae.get_base_model().config.image_token_index)
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)


        memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
        # print(memory_embs.shape)
        segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
       
        past_key_values = DynamicCache()
        segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#
        
        past_key_values = segment_compress_outputs.past_key_values
        # print(past_key_values)

        # --- 判断缓存类型 ---
        if hasattr(past_key_values, "key_cache"):
            # ✅ 旧版 transformers (<4.41)
            for i, _ in enumerate(past_key_values.key_cache):
                past_key_values.key_cache[i] = _[:, :, -self.mem_size:, :]
            for i, _ in enumerate(past_key_values.value_cache):
                past_key_values.value_cache[i] = _[:, :, -self.mem_size:, :]

        elif hasattr(past_key_values, "layers"):
            # ✅ 新版 transformers (>=4.41)
            for layer in past_key_values.layers:
                layer.keys = layer.keys[:, :, -self.mem_size:, :]
                layer.values = layer.values[:, :, -self.mem_size:, :]

        else:
            raise TypeError(
                f"Unsupported past_key_values type: {type(past_key_values)}"
          )


            



        left_key_values = DynamicCache()        
        with self.icae.disable_adapter():
            segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
            left_key_values = segment_compress_outputs.past_key_values

            # --- 兼容旧版 (transformers < 4.41) ---
            if hasattr(past_key_values, "key_cache"):
                for i, _ in enumerate(left_key_values.key_cache):
                    past_key_values.key_cache[i] = torch.cat(
                        (_,past_key_values.key_cache[i]), dim=2
                    )
                for i, _ in enumerate(left_key_values.value_cache):
                    past_key_values.value_cache[i] = torch.cat(
                        (_,past_key_values.value_cache[i]), dim=2
                    )

            # --- 兼容新版 DynamicCache (transformers >= 4.41) ---
            elif hasattr(past_key_values, "layers"):
                for i, layer in enumerate(past_key_values.layers):
                    layer.keys = torch.cat(
                        ( left_key_values.layers[i].keys,layer.keys), dim=2
                    )
                    layer.values = torch.cat(
                        ( left_key_values.layers[i].values,layer.values), dim=2
                    )

            else:
                raise TypeError(
                    f"Unsupported past_key_values type: {type(past_key_values)}"
                )

            # --- 继续 forward ---
            decoder_outputs = self.icae(
                inputs_embeds=right_prompt_answer_embs,
                past_key_values=past_key_values,
                use_cache=True,
                labels=labels,
            )

        
       
        logits = decoder_outputs.logits
        effective_logits = logits[:,:-1,:].reshape(-1, logits.size(-1))
    
        target_ids = labels[:,1:].reshape(-1)
        loss = self.loss_fct(effective_logits, target_ids)
        # print(loss)
        # print(decoder_outputs.loss)
        torch.cuda.empty_cache()
        return {"loss": loss, "logits": logits}
    
    def inference(
    self,

    left_prompt_ids:torch.LongTensor = None,
    right_prompt_answer_ids:torch.LongTensor = None,
    img_pad_ids: torch.LongTensor  =None,
    pixel_values :torch.LongTensor  =None,
    ):
        # self.memory_token_embed = nn.Parameter(torch.randn(1,self.mem_size,self.dim,dtype=torch.bfloat16).to('cuda'))
        # input_ids = input_ids.to('cuda')
        left_prompt_ids = left_prompt_ids.to('cuda')
        right_prompt_answer_ids = right_prompt_answer_ids.to('cuda')
        # print(left_prompt_ids)
        # print(right_prompt_answer_ids)
        img_pad_ids = img_pad_ids.to('cuda')
        pixel_values = pixel_values.to('cuda')
    

        batch_size = left_prompt_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
      


       
        # print(left_prompt_ids)
        left_prompt_embs = self.icae.get_base_model().get_input_embeddings()(left_prompt_ids)

        right_prompt_answer_embs = self.icae.get_base_model().get_input_embeddings()(right_prompt_answer_ids)
#11111       

        inputs_embeds = self.icae.get_base_model().get_input_embeddings()(img_pad_ids)
        image_features = self.icae.get_base_model().get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=-2,
                vision_feature_select_strategy="default",
            )
        image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
        special_image_mask = (
                (img_pad_ids == self.icae.get_base_model().config.image_token_index)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

     
         
       

        memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
        segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
        # print(segment_input_embedding.shape)
        past_key_values = DynamicCache()
        import time
        start = time.process_time()
        segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#
        end = time.process_time()
        print(f"compress时间:{end-start:.6f}s")
        past_key_values = segment_compress_outputs.past_key_values
        for i,_ in enumerate(past_key_values.key_cache):
            past_key_values.key_cache[i] = _[:,:,-self.mem_size:,:]
        for i,_ in enumerate(past_key_values.value_cache):
            past_key_values.value_cache[i] = _[:,:,-self.mem_size:,:]

            



        left_key_values = DynamicCache()
        generated_text = []     

        # with self.icae.disable_adapter():
        #     segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
        #     left_key_values = segment_compress_outputs.past_key_values
        #     for i,_ in enumerate(left_key_values.key_cache):
        #         past_key_values.key_cache[i] = torch.cat((_,past_key_values.key_cache[i]),dim=2)
        #     for i,_ in enumerate(left_key_values.value_cache):
        #         past_key_values.value_cache[i] = torch.cat((_,past_key_values.value_cache[i]),dim=2)

    
        #     output = right_prompt_answer_embs 
        #     attention_mask = torch.full(right_prompt_answer_ids.shape,1,dtype=torch.long).to(self.device)
        #     past_length = past_key_values.key_cache[0].shape[2] if past_key_values is not None else 0
        #     cache_position = torch.arange(past_length, right_prompt_answer_ids.shape[1]+past_length, dtype=torch.long, device=self.device)
        #     # print(cache_position)
        #     out = self.icae.generate(input_ids = right_prompt_answer_ids, past_key_values=past_key_values,cache_position=cache_position, use_cache=True,max_new_tokens=50,temperature=0.2,num_beams=1,do_sample=True)
        #     generated_text = self.tokenizer.decode(out[0][output.shape[1]:], skip_special_tokens=True)



        with self.icae.disable_adapter():
            segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
            left_key_values = segment_compress_outputs.past_key_values
            for i,_ in enumerate(left_key_values.key_cache):
                past_key_values.key_cache[i] = torch.cat((_,past_key_values.key_cache[i]),dim=2)
                # print(past_key_values.key_cache[i].shape)
            for i,_ in enumerate(left_key_values.value_cache):
                past_key_values.value_cache[i] = torch.cat((_,past_key_values.value_cache[i]),dim=2)
   
    
            output = right_prompt_answer_embs
            start = time.process_time()
            for i in range(50):    
                                 
                out = self.icae(inputs_embeds=output, past_key_values=past_key_values, use_cache=True)
                logit = out.logits[:, -1, :self.vocab_size-1]
                past_key_values = out.past_key_values
                next_token_id = torch.argmax(logit, dim=-1)                
                # if next_token_id.item() == 2:   # eos
                #     break
                # if next_token_id.item() == 151645:   #eos 2 
                #     break

                next_token_embed = self.icae.get_base_model().get_input_embeddings()(next_token_id).unsqueeze(1).to(device)

                output = next_token_embed
                generated_text.append(next_token_id.item())
        generated_text = self.tokenizer.decode(generated_text)
        end = time.process_time()
        print(f"decode时间:{end-start:.6f}s")
        return generated_text
