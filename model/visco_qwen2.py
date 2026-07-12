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

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="/home/ypzheng/Qwen2-VL-2B-Instruct")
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
        default=512,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    fixed_mem_size: int = field(
        default=18,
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



class VisCo_Qwen_Legacy(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        print(training_args.bf16)
        print(self.model_name)
        self.icae =Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)
        print(type(self.icae))
        self.training = self.model_args.train    
        
        # if self.training:    # indepedent model for gradient checkpointing
            # self.decoder = Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)

        self.vocab_size = self.icae.config.vocab_size + 1    # [PAD] token
        self.pad_token_id = self.vocab_size - 1
        # self.pad_token_id = -100
        self.mean_compression_rate = training_args.mean_compression_rate
        # tunable
        self.mem_size = self.training_args.fixed_mem_size
        self.vocab_size_with_mem = self.vocab_size + self.mem_size # so, the mem tokens are in the range [self.vocab_size, self.vocab_size + self.mem_size)

        # special tokens in addition to mem and length tokens
        self.ae_token_id = self.vocab_size_with_mem + 0
        self.lm_token_id = self.vocab_size_with_mem + 1
        self.ft_token_id = self.vocab_size_with_mem + 2        

        self.icae.resize_token_embeddings(self.vocab_size_with_mem+3) 
        
        # special tokens for qwen2-vl tokenizer
        self.bos_id = 151644
        self.eos_id = 151645
        print(lora_config)
        self.dim = self.icae.config.hidden_size
        # print_trainable_parameters(self.icae)
        # print(lora_config)
        self.icae = get_peft_model(self.icae, lora_config)
        print(self.icae.config)
        print(self.icae)
        print_trainable_parameters(self.icae)
        print("aaaa")
        print(self.vocab_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.memory_token_embed = nn.Embedding(self.mem_size+3, self.dim, padding_idx=None)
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
            state_dict = torch.load(self.training_args.restore_from)
            self.load_state_dict(state_dict,strict=False)
            print(f"Finished loading from {self.training_args.restore_from}")
        # self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                
        
    def compute_num_segments(self, total_length):
        assert total_length > 0
        num_segments = math.ceil(total_length / (self.mem_size * self.mean_compression_rate))
        return 1

# "input_ids": input_ids, "labels": labels, "prompt_answer_ids": prompt_answer_ids
# ,"img_pad_ids":img_pad_ids,"pixel_values":examples['pixel_values'],"image_grid_thw":examples['image_grid_thw']
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        prompt_answer_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        img_pad_ids: torch.LongTensor  =None,
        pixel_values :torch.LongTensor  =None,
        image_grid_thw:  torch.LongTensor  =None,
    ):
        # encoder part
        # print(f"aBefore forward pass: {torch.cuda.memory_allocated() / 1024 ** 3} GB")
        # print(input_ids.shape)
        # print(prompt_answer_ids)
        import time
        # print(self.memory_token_embed.weight.requires_grad)
        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)

        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)
        segment_length = math.ceil(total_length / num_segments)
        
        prompt_answer_embs = self.icae.get_base_model().model.embed_tokens(prompt_answer_ids)
#11111        
        inputs_embeds = self.icae.get_base_model().model.embed_tokens(img_pad_ids)
        pixel_values = pixel_values.type(self.icae.get_base_model().visual.get_dtype())
        # print(pixel_values)
        # print(image_grid_thw)
        #check一下是否为空
        # print(pixel_values.shape)
        image_embeds = self.icae.get_base_model().visual(pixel_values, grid_thw=image_grid_thw)
        # print(image_embeds.shape)

        # n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
        # n_image_features = image_embeds.shape[0]
        # print(n_image_tokens) #查看visual tokens的数量
        # if n_image_tokens != n_image_features:
        #     raise ValueError(
        #         f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
        #     )
        image_mask = (
            (img_pad_ids == self.icae.get_base_model().config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        # print(self.icae.get_base_model().config.image_token_id)
        # print(image_mask.shape)
        # print(image_mask)
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        # print(image_embeds.shape)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        # print(inputs_embeds.shape)
        # print(inputs_embeds)
#121111

            # print(prompt_answer_embs.requires_grad) 
        prompt_answer_embs.requires_grad=False     #111
        # 
        max_compressed_length = num_segments * self.mem_size
        compress_outputs = torch.zeros((self.training_args.per_device_train_batch_size,max_compressed_length, self.dim)).to(prompt_answer_embs)
        # print(f"bBefore forward pass: {torch.cuda.memory_allocated() / 1024 ** 3} GB")

        for segment_idx in range(num_segments):
            # print(inputs_embeds)
            # start_idx = segment_idx * segment_length
            # end_idx = min((segment_idx + 1) * segment_length, total_length)
            # segment_input_ids = input_ids[:, start_idx:end_idx]
            # segment_input_ids = inputs_embeds
            # print(segment_input_ids.shape)
            # print(self.append_sequence.shape)
            # segment_input_ids = torch.cat([segment_input_ids, self.append_sequence], dim=1)
            # mem_flag = segment_input_ids >= self.vocab_size
            # segment_input_embedding = self.icae.get_base_model().model.embed_tokens(segment_input_ids)
            # print(inputs_embeds)
            memory_embs = self.memory_token_embed(self.append_sequence - self.vocab_size).to(inputs_embeds)
            # print(memory_embs.shape)
            # print(memory_embs.shape)
            # print(memory_embs)
            # print(inputs_embeds)
            # print(memory_embs)
            segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
            # segment_input_embedding[mem_flag] = self.memory_token_embed(segment_input_ids[mem_flag] - self.vocab_size).to(segment_input_embedding)  # 替换原始张量
            #为了消除in-place写法导致无法启用checkpoint检查的bug而加的代码
            # segment_remain = segment_input_embedding[~mem_flag].unsqueeze(0).reshape(self.training_args.per_device_train_batch_size,-1,1536) #111
            # segment_new = self.memory_token_embed(segment_input_ids[mem_flag] - self.vocab_size).to(segment_input_embedding).unsqueeze(0).reshape(self.training_args.per_device_train_batch_size,-1,1536) #111
            # segment_input_embedding = torch.cat((segment_remain,segment_new),dim=1)#111
            # print(segment_input_embedding_==segment_input_embedding)
            # segment_input_embedding.to('cuda')
            # print(segment_input_embedding.shape)
            # print(segment_input_embedding)
            start = time.time()
            segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, output_hidden_states=True)#
            end = time.time()
            # print(f"compress time {end-start}")

            segment_compress_outputs = segment_compress_outputs.hidden_states[-1]
            # print(segment_compress_outputs.shape)
            # compress_outputs[:,segment_idx*self.mem_size: self.mem_size*(segment_idx+1),:] = segment_compress_outputs[mem_flag].reshape(self.training_args.per_device_train_batch_size,max_compressed_length,-1)
            compress_outputs = segment_compress_outputs[:,0:self.mem_size,:]
            # del segment_input_embedding
            # torch.cuda.empty_cache()
        # print(f"cBefore forward pass: {torch.cuda.memory_allocated() / 1024 ** 3} GB")    
        # decoder part

        decoder_mem_flag = (prompt_answer_ids >= self.vocab_size) & (prompt_answer_ids < self.vocab_size + self.mem_size)   # only mem tokens
        # print(decoder_mem_flag.shape)
        # print(decoder_mem_flag)
        # print(compress_outputs.shape)
        prompt_answer_embs[decoder_mem_flag] = compress_outputs.reshape(-1,self.dim)
        special_prompt = prompt_answer_ids >= self.vocab_size_with_mem
        # print(special_prompt)
        prompt_answer_embs[special_prompt]  = self.memory_token_embed(prompt_answer_ids[special_prompt] - self.vocab_size).to(prompt_answer_embs).view(-1,1536)

        start = time.time()

        if self.training:   # has an independent se.f.decoder
            #decoder_outputs = self.decoder(inputs_embeds=prompt_answer_embs, output_hidden_states=True)
            with self.icae.disable_adapter():
                 # print_trainable_parameters(self.icae)
                decoder_outputs = self.icae(inputs_embeds=prompt_answer_embs, output_hidden_states=True)
        else:
            with self.icae.disable_adapter():
                 # print_trainable_parameters(self.icae)
                decoder_outputs = self.icae(inputs_embeds=prompt_answer_embs, output_hidden_states=True)
            # decoder_outputs = self.decoder(inputs_embeds=prompt_answer_embs, output_hidden_states=True)
            # with self.icae.disable_adapter():   # no independent decoder; use self.icae
            #     # print_trainable_parameters(self.icae)
            #     decoder_outputs = self.icae(inputs_embeds=prompt_answer_embs, output_hidden_states=True)
        end = time.time()
        # print(f"decode time {end-start}")
        logits = decoder_outputs.logits
        effective_logits = logits[:,:-1,:].reshape(-1, logits.size(-1))
        target_ids = labels[:,1:].reshape(-1)
        loss = self.loss_fct(effective_logits, target_ids)
        return {"loss": loss, "logits": logits}
    
    
    def tokens_to_embeddings(self, token_ids):   # input_tokens can be either normal tokens and special tokens
        embeddings = self.icae.get_base_model().model.embed_tokens(token_ids)
        special_flags = token_ids >= self.vocab_size
        embeddings[special_flags] = self.memory_token_embed(token_ids[special_flags] - self.vocab_size).to(embeddings)    # replace special token's embedding from self.memory_token_embed
        return embeddings
    def inferecen_compress(self,
        input_ids: torch.LongTensor = None,
        prompt_answer_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        img_pad_ids: torch.LongTensor  =None,
        pixel_values :torch.LongTensor  =None,
        image_grid_thw:  torch.LongTensor  =None):

        import time
        start = time.time()

        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)

        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)
        segment_length = math.ceil(total_length / num_segments)
        
        prompt_answer_embs = self.icae.get_base_model().model.embed_tokens(prompt_answer_ids)
#11111        
        inputs_embeds = self.icae.get_base_model().model.embed_tokens(img_pad_ids)
        pixel_values = pixel_values.type(self.icae.get_base_model().visual.get_dtype())
        print(pixel_values.shape)
        image_embeds = self.icae.get_base_model().visual(pixel_values, grid_thw=image_grid_thw)
        print(image_embeds.shape)

        image_mask = (
            (img_pad_ids == self.icae.get_base_model().config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )

        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        prompt_answer_embs.requires_grad=False     #111
        # 
        max_compressed_length = num_segments * self.mem_size
        compress_outputs = torch.zeros((self.training_args.per_device_train_batch_size,max_compressed_length, self.dim)).to(prompt_answer_embs)
        
        end = time.time()
        # print(end-start)

        for segment_idx in range(num_segments):
            start_idx = segment_idx * segment_length
            end_idx = min((segment_idx + 1) * segment_length, total_length)
            memory_embs = self.memory_token_embed(self.append_sequence - self.vocab_size).to(inputs_embeds)

            segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
            segment_input_embedding.to('cuda')

            # start = time.time()
            segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, output_hidden_states=True)#
    
            
            segment_compress_outputs = segment_compress_outputs.hidden_states[-1]
            # print(segment_compress_outputs.shape)
            # compress_outputs[:,segment_idx*self.mem_size: self.mem_size*(segment_idx+1),:] = segment_compress_outputs[mem_flag].reshape(self.training_args.per_device_train_batch_size,max_compressed_length,-1)
            compress_outputs = segment_compress_outputs[:,0:self.mem_size,:]
            del segment_input_embedding
            # torch.cuda.empty_cache()
        decoder_mem_flag = (prompt_answer_ids >= self.vocab_size) & (prompt_answer_ids < self.vocab_size + self.mem_size)   # only mem tokens
        prompt_answer_embs[decoder_mem_flag] = compress_outputs.reshape(-1,1536)
        special_prompt = prompt_answer_ids >= self.vocab_size_with_mem
        prompt_answer_embs[special_prompt]  = self.memory_token_embed(prompt_answer_ids[special_prompt] - self.vocab_size).to(prompt_answer_embs).view(-1,1536)
        end = time.time()
        print(end-start)
        return prompt_answer_embs
    
    def _compress(
        self,
        input_ids: torch.LongTensor = None
    ):  # for inference; compress a fixed length of input into memory slots

        batch_size = input_ids.size(0)
        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)
        segment_length = math.ceil(total_length / num_segments)
        
        max_compressed_length = num_segments * self.mem_size
        compress_outputs = torch.zeros((max_compressed_length, self.dim))
        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)
        for segment_idx in range(num_segments):
            start_idx = segment_idx * segment_length
            end_idx = min((segment_idx + 1) * segment_length, total_length)
            segment_input_ids = input_ids[:, start_idx:end_idx]
            print(segment_input_ids.shape)
            print(self.append_sequence.shape)
            segment_input_ids = torch.cat([segment_input_ids, self.append_sequence], dim=1)
            mem_flag = segment_input_ids >= self.vocab_size

            segment_input_embedding = self.icae.get_base_model().model.embed_tokens(segment_input_ids)
            segment_input_embedding[mem_flag] = self.memory_token_embed(segment_input_ids[mem_flag] - self.vocab_size).to(segment_input_embedding)

            # compress the current segment
            segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, output_hidden_states=True)
            segment_compress_outputs = segment_compress_outputs.hidden_states[-1]
            
            # collect memory tokens
            compress_outputs[segment_idx*self.mem_size: self.mem_size*(segment_idx+1)] = segment_compress_outputs[mem_flag]
            
            del segment_input_ids, segment_input_embedding
            torch.cuda.empty_cache()
        
        return compress_outputs
    



def kv_cache_mem_mb(past_key_values):
    total_elems = 0
    for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
        # print(k.shape, v.shape)
        total_elems += k.numel() + v.numel()
    bytes_per_elem = past_key_values.key_cache[0].element_size()  # 2 for fp16/bf16, 4 for fp32
    mem_mb = total_elems * bytes_per_elem / 1024**2
    return mem_mb



from transformers.cache_utils import DynamicCache


import torch
import torch.nn.functional as F


def _build_token_repr_from_all_layer_values(value_cache_list):
    """
    value_cache_list: list of length num_layers
        each item shape: [1, H, L, D]

    return:
        feat_raw:   [L, num_layers * H * D]
        feat_norm:  [L, num_layers * H * D]  (L2 normalized)
        importance: [L]  (用于 merge 时加权)
    """
    per_layer = []
    for v in value_cache_list:
        # v: [1, H, L, D]
        # -> [L, H*D]
        x = v[0].permute(1, 0, 2).contiguous().flatten(1)
        per_layer.append(x)

    feat_raw = torch.cat(per_layer, dim=-1).float()   # [L, 28*H*D]
    feat_norm = F.normalize(feat_raw, p=2, dim=-1)
    importance = feat_raw.norm(p=2, dim=-1) + 1e-6    # [L]

    return feat_raw, feat_norm, importance


def _greedy_make_groups_from_similarity(feat_norm, keep_num):
    """
    feat_norm: [L, C]
    keep_num:  目标保留 token 数，例如 L=16, keep_num=8

    return:
        groups: 例如 [[0,5], [1,9], [2], [3,7], ...]
                len(group)=2 表示 merge 一对
                len(group)=1 表示该 token 原样保留
        sim: [L, L]
    """
    device = feat_norm.device
    L = feat_norm.size(0)
    merge_num = L - keep_num

    sim = feat_norm @ feat_norm.t()   # [L, L]

    # 只看上三角，避免 (i,j)/(j,i) 重复
    tri_i, tri_j = torch.triu_indices(L, L, offset=1, device=device)
    tri_sim = sim[tri_i, tri_j]

    # 从大到小排序，贪心选不冲突的 pair
    order = torch.argsort(tri_sim, descending=True)

    used = torch.zeros(L, dtype=torch.bool, device=device)
    pairs = []

    for oid in order:
        i = tri_i[oid].item()
        j = tri_j[oid].item()
        if used[i] or used[j]:
            continue
        used[i] = True
        used[j] = True
        pairs.append((i, j))
        if len(pairs) == merge_num:
            break

    # 组成 groups：pair 是 merge；其余单独保留
    paired = set()
    groups = []
    for i, j in pairs:
        groups.append([i, j])
        paired.add(i)
        paired.add(j)

    for t in range(L):
        if t not in paired:
            groups.append([t])

    # 按原始位置排序，尽量减小位置扰动
    groups.sort(key=lambda g: min(g))

    return groups, sim


def _merge_kv_and_memory_by_groups(past_key_values, memory_embs, groups, importance):
    """
    past_key_values.key_cache / value_cache:
        list of num_layers
        each tensor shape [1, H, L, D]

    memory_embs:
        [1, L, C]

    groups:
        [[i,j], [k], ...]
    """
    device = memory_embs.device
    dtype_mem = memory_embs.dtype

    new_key_cache = []
    new_value_cache = []

    # 先 merge memory_embs
    new_mem_list = []
    for g in groups:
        if len(g) == 1:
            idx = g[0]
            new_mem_list.append(memory_embs[:, idx:idx+1, :])
        else:
            i, j = g
            wi = importance[i] / (importance[i] + importance[j])
            wj = 1.0 - wi
            wi = wi.to(dtype=dtype_mem, device=device)
            wj = wj.to(dtype=dtype_mem, device=device)

            merged_mem = wi * memory_embs[:, i:i+1, :] + wj * memory_embs[:, j:j+1, :]
            new_mem_list.append(merged_mem)

    new_memory_embs = torch.cat(new_mem_list, dim=1)   # [1, keep_num, C]

    # 再 merge 每一层的 K/V
    for k_layer, v_layer in zip(past_key_values.key_cache, past_key_values.value_cache):
        # k_layer / v_layer: [1, H, L, D]
        dtype_kv = k_layer.dtype

        new_k_list = []
        new_v_list = []

        for g in groups:
            if len(g) == 1:
                idx = g[0]
                new_k_list.append(k_layer[:, :, idx:idx+1, :])
                new_v_list.append(v_layer[:, :, idx:idx+1, :])
            else:
                i, j = g
                wi = importance[i] / (importance[i] + importance[j])
                wj = 1.0 - wi
                wi = wi.to(dtype=dtype_kv, device=k_layer.device)
                wj = wj.to(dtype=dtype_kv, device=k_layer.device)

                merged_k = wi * k_layer[:, :, i:i+1, :] + wj * k_layer[:, :, j:j+1, :]
                merged_v = wi * v_layer[:, :, i:i+1, :] + wj * v_layer[:, :, j:j+1, :]

                new_k_list.append(merged_k)
                new_v_list.append(merged_v)

        new_key_cache.append(torch.cat(new_k_list, dim=2))    # [1, H, keep_num, D]
        new_value_cache.append(torch.cat(new_v_list, dim=2))  # [1, H, keep_num, D]

    past_key_values.key_cache = new_key_cache
    past_key_values.value_cache = new_value_cache

    return past_key_values, new_memory_embs
class VisCo_Qwen2(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        print(training_args.bf16)
        self.icae =Qwen2VLForConditionalGeneration.from_pretrained("/home/ypzheng/Qwen2-VL-2B-Instruct", torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, attn_implementation="eager", resume_download=True)
        print(type(self.icae))
        self.training = self.model_args.train    
        
        # if self.training:    # indepedent model for gradient checkpointing
            # self.decoder = Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)

        self.vocab_size = self.icae.config.vocab_size + 1    # [PAD] token
        self.pad_token_id = 151643
    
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
        self.bos_id = 151644
        self.eos_id = 151645
        # print(lora_config)
        self.dim = self.icae.config.hidden_size
        # print_trainable_parameters(self.icae)
        # print(lora_config)
        self.icae = get_peft_model(self.icae, lora_config)
        self.compress_time=0
        self.decode_time =0
        self.visual_time=0
        # print(self.icae.config)
        # print(self.icae)
        print_trainable_parameters(self.icae)

        
        print(self.vocab_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.memory_token_embed = nn.Parameter(torch.randn(1,self.mem_size,self.dim,dtype=torch.bfloat16).to(device))
        print(self.memory_token_embed.shape)
        self.memory_token_embed.requires_grad = True
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.tokenizer = AutoTokenizer.from_pretrained("/home/ypzheng/Qwen2-VL-2B-Instruct", use_fast=False)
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
            state_dict = torch.load(self.training_args.restore_from)
            self.load_state_dict(state_dict,strict=True)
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
        input_ids: torch.LongTensor = None,
        left_prompt_ids:torch.LongTensor = None,
        right_prompt_answer_ids:torch.LongTensor = None,
        prompt_answer_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        img_pad_ids: torch.LongTensor  =None,
        pixel_values :torch.LongTensor  =None,
        image_grid_thw:  torch.LongTensor  =None,
    ):

       
        
        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        total_length = input_ids.size(1)
        # print(left_prompt_ids.shape)
        left_prompt_embs = self.icae.get_base_model().model.embed_tokens(left_prompt_ids)

        right_prompt_answer_embs = self.icae.get_base_model().model.embed_tokens(right_prompt_answer_ids)
#11111       

        inputs_embeds = self.icae.get_base_model().model.embed_tokens(img_pad_ids)
        # pixel_values = pixel_values.type(self.icae.get_base_model().visual.get_dtype())
        
  
        image_embeds = self.icae.get_base_model().visual(pixel_values, grid_thw=image_grid_thw)
        image_mask = (
            (img_pad_ids == self.icae.get_base_model().config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

       


        # for segment_idx in range(num_segments):

        memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
        # print(memory_embs.shape)
        segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
        past_key_values = DynamicCache()
        segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#

        past_key_values = segment_compress_outputs.past_key_values
        for i,_ in enumerate(past_key_values.key_cache):
            
            past_key_values.key_cache[i] = _[:,:,-self.mem_size:,:]
        for i,_ in enumerate(past_key_values.value_cache):
            past_key_values.value_cache[i] = _[:,:,-self.mem_size:,:]

            



        left_key_values = DynamicCache()        
        with self.icae.disable_adapter():
            segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
            left_key_values = segment_compress_outputs.past_key_values
            for i,_ in enumerate(left_key_values.key_cache):
                past_key_values.key_cache[i] = torch.cat((past_key_values.key_cache[i],_),dim=2)
            for i,_ in enumerate(left_key_values.value_cache):
                past_key_values.value_cache[i] = torch.cat((past_key_values.value_cache[i],_),dim=2)
            decoder_outputs = self.icae(inputs_embeds=right_prompt_answer_embs, past_key_values=past_key_values, use_cache=True)
        
       
        logits = decoder_outputs.logits
        effective_logits = logits[:,:-1,:].reshape(-1, logits.size(-1))
        target_ids = labels[:,1:].reshape(-1)
        loss = self.loss_fct(effective_logits, target_ids)
        return {"loss": loss, "logits": logits}
    
    def inference(
    self,
    input_ids: torch.LongTensor = None,
    left_prompt_ids:torch.LongTensor = None,
    right_prompt_answer_ids:torch.LongTensor = None,
    prompt_answer_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    img_pad_ids: torch.LongTensor  =None,
    pixel_values :torch.LongTensor  =None,
    image_grid_thw:  torch.LongTensor  =None,
    ):
        input_ids = input_ids.to('cuda')
        left_prompt_ids = left_prompt_ids.to('cuda')
        right_prompt_answer_ids = right_prompt_answer_ids.to('cuda')
        img_pad_ids = img_pad_ids.to('cuda')
        pixel_values = pixel_values.to('cuda')
        image_grid_thw = image_grid_thw.to('cuda')

        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)

        total_length = input_ids.size(1)
        # num_segments = self.compute_num_segments(total_length)

        # print(left_prompt_ids)
        left_prompt_embs = self.icae.get_base_model().model.embed_tokens(left_prompt_ids)
        right_prompt_answer_embs = self.icae.get_base_model().model.embed_tokens(right_prompt_answer_ids)
#11111        
        inputs_embeds = self.icae.get_base_model().model.embed_tokens(img_pad_ids)
        pixel_values = pixel_values.type(self.icae.get_base_model().visual.get_dtype())
        import time
        start = time.time()
        image_embeds = self.icae.get_base_model().visual(pixel_values, grid_thw=image_grid_thw)
        end = time.time()
        print(f"visual time {end-start}")
        self.visual_time += end-start
        image_mask = (
            (img_pad_ids == self.icae.get_base_model().config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        self.mem_size = 36
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

     
         
        # max_compressed_length = num_segments * self.mem_size
       


        # for segment_idx in range(num_segments):

        memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
        segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
        past_key_values = DynamicCache()
        import time
        start = time.time()
        segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#
        end = time.time()
        print(f"compress time {end-start}")
        self.compress_time += end-start
        past_key_values = segment_compress_outputs.past_key_values
        #28层
        for i,_ in enumerate(past_key_values.key_cache):
            
            #_ shape:1,2,L,128
            past_key_values.key_cache[i] = _[:,:,-self.mem_size:,:]
        for i,_ in enumerate(past_key_values.value_cache):
            past_key_values.value_cache[i] = _[:,:,-self.mem_size:,:]
        print("KV cache memory:", kv_cache_mem_mb(past_key_values), "MB")
        # shape: 1,L,1536
        print("seg shape", segment_input_embedding.shape)
        # shape: 1, mem_size, 1536
        print("mem shape", memory_embs.shape)

        #merge code here
        # with torch.no_grad():
            
        #     old_mem_size = self.mem_size
        #     new_mem_size = old_mem_size // 4   # 例如 16 -> 8

        #     # 1) 只用 28 层 value_cache 构造每个 token 的表示
        #     feat_raw, feat_norm, importance = _build_token_repr_from_all_layer_values(
        #         past_key_values.value_cache
        #     )

        #     # 2) 基于 cosine similarity 贪心找最相似的不重复 pair
        #     groups, sim = _greedy_make_groups_from_similarity(
        #         feat_norm=feat_norm,
        #         keep_num=new_mem_size
        #     )

        #     # 可选：打印一下 merge 对
        #     print("merge groups:", groups)

        #     # 3) 用同一组 groups 去 merge 所有层的 K/V + memory_embs
        #     past_key_values, memory_embs = _merge_kv_and_memory_by_groups(
        #         past_key_values=past_key_values,
        #         memory_embs=memory_embs,
        #         groups=groups,
        #         importance=importance
        #     )

        #     # 4) 更新 mem_size
        #     self.mem_size = new_mem_size
        #merge end


        left_key_values = DynamicCache()
        generated_text = []        
        with self.icae.disable_adapter():
            segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
            left_key_values = segment_compress_outputs.past_key_values
            for i,_ in enumerate(left_key_values.key_cache):
                past_key_values.key_cache[i] = torch.cat((past_key_values.key_cache[i],_),dim=2)
            for i,_ in enumerate(left_key_values.value_cache):
                past_key_values.value_cache[i] = torch.cat((past_key_values.value_cache[i],_),dim=2)
   
            print("KV cache memory:", kv_cache_mem_mb(past_key_values), "MB")

            output = right_prompt_answer_embs
            
            with torch.no_grad():
                for i in range(800):    
                    
                    out = self.icae(inputs_embeds=output, past_key_values=past_key_values, use_cache=True)
                    if i==1:
                        end = time.time()
                        print(f"decode time {end-start}")
                        self.decode_time += end-start
                    logit = out.logits[:, -1, :self.vocab_size-1]
                    past_key_values = out.past_key_values
                    next_token_id = torch.argmax(logit, dim=-1)                
                    if next_token_id.item() == 2:   # eos
                        break
                    if next_token_id.item() == 151645:   #eos 2 
                        break
                    # s1 = time.time()
                    next_token_embed = self.icae.get_base_model().model.embed_tokens(next_token_id).unsqueeze(1).to(device)
                    # e1 = time.time()
                    # print(e1-s1)
                    output = next_token_embed
                    generated_text.append(next_token_id.item())
        # print(generated_text)
            
        print(self.visual_time)
        print(self.compress_time)
        print(self.decode_time)
        generated_text = self.tokenizer.decode(generated_text)
        # generated_text = self.tokenizer.decode(decoder_outputs[0][:-1])
        return generated_text






class VisCo_Qwen3(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        print(training_args.bf16)
        self.icae =Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)
        print(type(self.icae))
        self.training = self.model_args.train    
        
        # if self.training:    # indepedent model for gradient checkpointing
            # self.decoder = Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=torch.float16 if training_args.bf16 is False else torch.bfloat16, use_flash_attention_2=True, resume_download=True)

        self.vocab_size = self.icae.config.vocab_size + 1    # [PAD] token
        self.pad_token_id = self.vocab_size - 1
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
        self.bos_id = 151644
        self.eos_id = 151645
        print(lora_config)
        self.dim = self.icae.config.hidden_size
        # print_trainable_parameters(self.icae)
        # print(lora_config)
        # self.icae = get_peft_model(self.icae, lora_config)
        print(self.icae.config)
        print(self.icae)
        print_trainable_parameters(self.icae)
        print("aaaa")
        
        print(self.vocab_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.memory_token_embed = nn.Parameter(torch.randn(1,self.mem_size,self.dim,dtype=torch.bfloat16).to(device))
        print(self.memory_token_embed.shape)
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
            state_dict = torch.load(self.training_args.restore_from)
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
        input_ids: torch.LongTensor = None,
        left_prompt_ids:torch.LongTensor = None,
        right_prompt_answer_ids:torch.LongTensor = None,
        prompt_answer_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        img_pad_ids: torch.LongTensor  =None,
        pixel_values :torch.LongTensor  =None,
        image_grid_thw:  torch.LongTensor  =None,
    ):

    
        
        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)

        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)

        # print(left_prompt_ids)
        left_prompt_embs = self.icae.model.embed_tokens(left_prompt_ids)
        right_prompt_answer_embs = self.icae.model.embed_tokens(right_prompt_answer_ids)
#11111        
        inputs_embeds = self.icae.model.embed_tokens(img_pad_ids)
        pixel_values = pixel_values.type(self.icae.visual.get_dtype())
        image_embeds = self.icae.visual(pixel_values, grid_thw=image_grid_thw)
        image_mask = (
            (img_pad_ids == self.icae.config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

     
         
        max_compressed_length = num_segments * self.mem_size
       


        for segment_idx in range(num_segments):

            memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
            # print(memory_embs.shape)
            segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
            past_key_values = DynamicCache()
            segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#
            
            past_key_values = segment_compress_outputs.past_key_values
            for i,_ in enumerate(past_key_values.key_cache):
                past_key_values.key_cache[i] = _[:,:,-self.mem_size:,:]
            for i,_ in enumerate(past_key_values.value_cache):
                past_key_values.value_cache[i] = _[:,:,-self.mem_size:,:]

            



        left_key_values = DynamicCache()        
        # with self.icae.disable_adapter():
        segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
        left_key_values = segment_compress_outputs.past_key_values
        for i,_ in enumerate(left_key_values.key_cache):
            past_key_values.key_cache[i] = torch.cat((past_key_values.key_cache[i],_),dim=2)
        for i,_ in enumerate(left_key_values.value_cache):
            past_key_values.value_cache[i] = torch.cat((past_key_values.value_cache[i],_),dim=2)
        decoder_outputs = self.icae(inputs_embeds=right_prompt_answer_embs, past_key_values=past_key_values, use_cache=True)
        
       
        logits = decoder_outputs.logits
        # print(right_prompt_answer_embs.shape)
        # print(logits.shape)
        # print(labels.shape)
        effective_logits = logits[:,:-1,:].reshape(-1, logits.size(-1))
        target_ids = labels[:,1:].reshape(-1)
        loss = self.loss_fct(effective_logits, target_ids)
        return {"loss": loss, "logits": logits}
    
    def inference(
    self,
    input_ids: torch.LongTensor = None,
    left_prompt_ids:torch.LongTensor = None,
    right_prompt_answer_ids:torch.LongTensor = None,
    prompt_answer_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    img_pad_ids: torch.LongTensor  =None,
    pixel_values :torch.LongTensor  =None,
    image_grid_thw:  torch.LongTensor  =None,
    ):
        input_ids = input_ids.to('cuda')
        left_prompt_ids = left_prompt_ids.to('cuda')
        right_prompt_answer_ids = right_prompt_answer_ids.to('cuda')
        img_pad_ids = img_pad_ids.to('cuda')
        pixel_values = pixel_values.to('cuda')
        image_grid_thw = image_grid_thw.to('cuda')

        batch_size = input_ids.size(0)
        self.training_args.per_device_train_batch_size = batch_size
        self.append_sequence = torch.arange(self.vocab_size, self.vocab_size + self.mem_size, dtype=torch.long, device=device).unsqueeze(0)    # mem tokens
        self.append_sequence = self.append_sequence.repeat(self.training_args.per_device_train_batch_size,1)

        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)

        # print(left_prompt_ids)
        left_prompt_embs = self.icae.model.embed_tokens(left_prompt_ids)
        right_prompt_answer_embs = self.icae.model.embed_tokens(right_prompt_answer_ids)
#11111        
        inputs_embeds = self.icae.model.embed_tokens(img_pad_ids)
        pixel_values = pixel_values.type(self.icae.visual.get_dtype())
        image_embeds = self.icae.visual(pixel_values, grid_thw=image_grid_thw)
        image_mask = (
            (img_pad_ids == self.icae.config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

     
         
        max_compressed_length = num_segments * self.mem_size
       


        for segment_idx in range(num_segments):

            memory_embs = self.memory_token_embed.repeat(batch_size,1,1).to(self.device)
            segment_input_embedding = torch.cat([inputs_embeds,memory_embs],dim=1)
            past_key_values = DynamicCache()
            segment_compress_outputs = self.icae(inputs_embeds=segment_input_embedding, past_key_values=past_key_values, use_cache=True)#
            
            past_key_values = segment_compress_outputs.past_key_values
            for i,_ in enumerate(past_key_values.key_cache):
                past_key_values.key_cache[i] = _[:,:,-self.mem_size:,:]
            for i,_ in enumerate(past_key_values.value_cache):
                past_key_values.value_cache[i] = _[:,:,-self.mem_size:,:]

            



        left_key_values = DynamicCache()
        generated_text = []        
        # with self.icae.disable_adapter():
        segment_compress_outputs = self.icae(inputs_embeds=left_prompt_embs, past_key_values=left_key_values, use_cache=True)
        left_key_values = segment_compress_outputs.past_key_values
        for i,_ in enumerate(left_key_values.key_cache):
            past_key_values.key_cache[i] = torch.cat((past_key_values.key_cache[i],_),dim=2)
        for i,_ in enumerate(left_key_values.value_cache):
            past_key_values.value_cache[i] = torch.cat((past_key_values.value_cache[i],_),dim=2)

        # print(right_prompt_answer_embs.shape)
        # decoder_outputs = self.icae(inputs_embeds=right_prompt_answer_embs, past_key_values=past_key_values, use_cache=True)
        # decoder_outputs = self.icae.generate(inputs_embeds=right_prompt_answer_embs, past_key_values=past_key_values, use_cache=True,max_length=128)
        output = right_prompt_answer_embs
        for i in range(128):    
                        
            # for  _ in past_key_values.value_cache:
            #     print(_.shape)
            # for _ in past_key_values.key_cache:
            #     print(_.shape)            
            out = self.icae(inputs_embeds=output, past_key_values=past_key_values, use_cache=True)
            logit = out.logits[:, -1, :self.vocab_size-1]
            past_key_values = out.past_key_values
            next_token_id = torch.argmax(logit, dim=-1)                
            if next_token_id.item() == 2:   # eos
                break
            if next_token_id.item() == 151645:   # 测试zero-shot能力
                break

            next_token_embed = self.icae.model.embed_tokens(next_token_id).unsqueeze(1).to(device)

            output = next_token_embed
            generated_text.append(next_token_id.item())
        generated_text = self.tokenizer.decode(generated_text)
        # generated_text = self.tokenizer.decode(decoder_outputs[0][:-1])
        return generated_text
