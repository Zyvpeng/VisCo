from transformers import Trainer
import os
import torch
import random

from transformers.trainer_utils import get_last_checkpoint
import math
from VisCo.utils.callbacks import MyCallback
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)
def train_model(model, train_dataset, eval_dataset, training_args, data_collator=None):
    pretrain_ar_test = MyCallback(step_interval=2000) 
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            print(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
    
    if max(training_args.per_device_train_batch_size, training_args.per_device_eval_batch_size) == 1:
        data_collator = None
        
    # print training_args at local_rank 0
    local_rank = int(os.getenv('LOCAL_RANK', '0'))
    if local_rank == 0:
        print(training_args)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        # callbacks=[pretrain_ar_test]
    )

    checkpoint = None
    
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    print(f"Loaded from the checkpoint: {checkpoint}")

    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()
    trainer.log_metrics("train", train_result.metrics)
    metrics = trainer.evaluate()
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)


def text_extraction(input_ids, length, lm_ratio=0.0):
    
    input_len = len(input_ids)
    assert input_len >= 1, f"Error: invalid input length ({input_len})"
    
    # ae
    if random.random() >= lm_ratio: 
        if input_len <= length: # if shorter, keep the complete text
            return input_ids, []
        else:
            last_start = input_len - length
            random_start = random.randint(0, last_start)
            return input_ids[random_start: random_start+length], []
    
    # lm    
    if input_len <= length:
        r = random.randint(0, input_len-1)
        return input_ids[:r+1], input_ids[r+1:]
    else:
        last_start = input_len - length
        random_start = random.randint(0, last_start)
        return input_ids[random_start: random_start+length], input_ids[random_start+length:]


def pretrain_tokenize_function(examples, model, mem, lm_ratio=0.0):
    #text_output = model.tokenizer(examples["input"], truncation=False, padding=False, return_attention_mask=False)
    text_output = model.tokenizer(examples["text"], truncation=False, padding=False, return_attention_mask=False)
    text_output['prompt_answer_ids'] = []
    text_output['labels'] = []

    max_len = model.training_args.model_max_length  # heuristic

    for idx in range(len(text_output["input_ids"])):
        
        ae = True
        a, b = text_extraction(text_output["input_ids"][idx], max_len, lm_ratio=lm_ratio)
        length_a = len(a)
        num_segments = model.compute_num_segments(length_a)
        total_mem_length = num_segments * model.mem_size
        
        if len(b) > model.training_args.min_tokens_for_lm:  # avoid too few tokens for lm, which is a waste of computing
            ae = False
            b = b[:max_len]

        text_output['input_ids'][idx] = a

        # decoder part: note that in v2, we add mem_tokens to the prompt_ids for easy implementation; which is different from v1 implementation where mem tokens are not in the prompt_ids
        if ae:  # autoencoding objective
            prompt_ids = [mem[0]] * total_mem_length + [model.ae_token_id]
            answer_ids = a + [model.eos_id]    # if ae, eos token
        else:   # lm objective
            prompt_ids = [mem[0]] * total_mem_length
            if model.training_args.add_special_token_for_lm:
                prompt_ids += [model.lm_token_id]
            answer_ids = b   # if lm, no eos token

        text_output['prompt_answer_ids'].append(prompt_ids + answer_ids)
        if ae:
            labels = [-100] * len(prompt_ids) + answer_ids
        else:
            labels = [-100] * len(prompt_ids) + [-100] * model.training_args.leave_tokens_for_lm + answer_ids[model.training_args.leave_tokens_for_lm:] # no loss for leave_tokens_for_lm
        text_output['labels'].append(labels)
        assert len(text_output['prompt_answer_ids'][-1]) == len(labels)
        
    return text_output


def instruct_ft_tokenize_function(examples, model, mem):
    text_output = model.tokenizer(examples["input"], max_length=512, truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    prompt_output = model.tokenizer(examples["prompt"], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    label_output = model.tokenizer(examples["answer"], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    text_output['prompt_answer_ids'] = []
    text_output['labels'] = []

    max_len = model.training_args.model_max_length  # heuristic

    for idx in range(len(text_output["input_ids"])):
        
        length = len(text_output["input_ids"][idx])
        # print(length)
        num_segments = model.compute_num_segments(length)
        total_mem_length = num_segments * model.mem_size
        
        prompt_ids = [mem[0]] * total_mem_length + [model.ft_token_id] + prompt_output['input_ids'][idx]
        prompt_ids = [1, 733, 16289, 28793] + prompt_ids + [733, 28748, 16289, 28793]   # special formats for prompt in Mistral
        answer_ids = label_output['input_ids'][idx] + [model.eos_id]

        text_output['prompt_answer_ids'].append(prompt_ids + answer_ids)
            
        labels = [-100] * len(prompt_ids) + answer_ids
        text_output['labels'].append(labels)
        
        assert len(text_output['prompt_answer_ids'][-1]) == len(labels)
        
    return text_output

from transformers import AutoProcessor,LlavaProcessor
from qwen_vl_utils import process_vision_info
print(111)
processor = AutoProcessor.from_pretrained("/home/ypzheng/Qwen2-VL-2B-Instruct", torch_dtype=torch.float16)
# llava_processor = AutoProcessor.from_pretrained("/home/ypzheng/llava15", torch_dtype=torch.float16)
llava_processor = LlavaProcessor.from_pretrained("/home/ypzheng/llava15", torch_dtype=torch.float16)
# print(123)
import re
def extract_image_pad_content(input_text):
    # 使用正则表达式匹配 `<|image_pad|>` 之间的内容
    # 其中，`<|image_pad|>` 会被匹配为实际的字符 `<|image_pad|>`
    pattern = r"(<\|image_pad\|>.*?<\|image_pad\|>)"

    # 使用 re.findall() 获取所有匹配的部分
    result = re.findall(pattern, input_text)

    # 返回找到的所有内容
    return result







def instruct_ft_tokenize_qwen_fuction_flickr(examples, model, mem):
    # print(examples['question'])
    examples['question'] = []
    for i,e in enumerate(examples['caption']):
        examples['question'].append(' Describe the image in one sentence.')

    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output

import base64
import io
from PIL import Image

def instruct_ft_tokenize_qwen_fuction_mmb(examples, model, mem):

    img_path = []
    for i,e in enumerate(examples['question']):
        # print(examples[i])
        question = examples['question'][i]
        prompt = ""
        # if examples['hint'][i] is not None:
        #     prompt = f"Hint: {examples['hint'][i]}\n"
        prompt+= f"{examples['question'][i]}\n"
        for option in ["A", "B", "C", "D"]:
            if examples[option][i] is not None:
                prompt+= f"{option}. {examples[option][i]}\n"
        # prompt+= "请直接回答选项字母."
        prompt+="Answer with the option's letter from the given choices directly."

        examples['question'][i] = prompt
        
        
        if examples["image"][i].isdigit():
            image = Image.open(os.path.join("/home/ypzheng/LMUData/images/MMBench", examples["image"][i])+".jpg")
        else:
            img_data = base64.b64decode(examples["image"][i])
            image_bytes = io.BytesIO(img_data)
            # 打开字节流，转换为 PIL 图像
            image = Image.open(image_bytes)
        if image.mode in ('RGBA', 'P', 'LA'):
            image = image.convert('RGB')
        img_path.append(image)

    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)



    
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output

def instruct_ft_tokenize_qwen_fuction_sqa(examples, model, mem):
    
    for i,e in enumerate(examples['question']):
        choice = "The choice are: "
        for _ in examples['choices'][i]:
            choice+=_
            choice+=", "

        examples['question'][i]+= choice+"please only answer a number, if the first choice is right, answer 0, if the second choice answer 1, and so on."
    print(examples['question'])
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output


def instruct_ft_tokenize_qwen_fuction_hallu(examples, model, mem):
    
    for i,e in enumerate(examples['question']):
        examples['question'][i]+= ' please answer yes or no'

    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['gt_answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output

def instruct_ft_tokenize_qwen_fuction_gqa(examples, model, mem):
    
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+= ' please answer in one word.'
    img_path = []

    for i,e in enumerate(examples['image']):
        image = Image.open(os.path.join("/home/ypzheng/VLM_ICAE/data/gqa_testdev_images", examples["image"][i]))
        image = image.convert('RGB')
        img_path.append(image)
    query_output = model.tokenizer(examples['text'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['text'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    # img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output

def instruct_ft_tokenize_qwen_fuction_ocrvqa(examples, model, mem):
    new_example = []
    new_answer = []
    for i,e in enumerate(examples['questions']):
        examples['questions'][i][0]+= " please answer in short."
        new_example.append(examples['questions'][i][0])
        new_answer.append(examples['answers'][i][0])

    query_output = model.tokenizer(new_example,max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(new_answer, truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)

    # print(examples['questions'][:][0])
    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output





def instruct_ft_tokenize_qwen_fuction_pope(examples, model, mem):
    
    for i,e in enumerate(examples['question']):
        examples['question'][i]+= " please answer yes or no."
        # examples['question'][i]+= " please only answer A B C or D , only answer one word."

    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        

    return query_output

def instruct_ft_tokenize_qwen_fuction_v3(examples, model, mem):
    
    # img_path = []
    # for i,e in enumerate(examples['question']):
    #     # print(examples[i])
    #     examples['question'][i] = "You must choose among A,B,C and D. The question is: "+ examples['question'][i] + " "+ ("A: " + examples['A'][i] if examples['A'][i] else "A: None")+" " + ("B: " + examples['B'][i] if examples['B'][i] else "B: None")+" "  + ("C: " + examples['C'][i] if examples['C'][i] else "C: None") +" " + ("D: " + examples['D'][i] if examples['D'][i] else "D: None")+" "  + " Please just answer A B C or D. Don't answer any other words."
    #     img_data = base64.b64decode(examples["image"][i])
    #     image_bytes = io.BytesIO(img_data)
    #     # 打开字节流，转换为 PIL 图像
    #     image = Image.open(image_bytes)
    #     img_path.append(image)
    # print(examples['question'])
#     for i,e in enumerate(examples['question']):
#         examples['question'][i]+= ' answer the question as short as possible, must within 3 words.'
# #    print(examples)

    # for i,e in enumerate(examples['question']):
    #     choice = "The choice are: "
    #     for _ in examples['choices'][i]:
    #         choice+=_
    #         choice+=", "
    #         examples['question'][i]+= choice+"please only answer a number, if the first choice is right, answer 0, if the second choice answer 1, and so on."
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+= ' please answer in one word.'
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+= " please answer yes or no."
    #     examples['question'][i]+= " please answer yes or no."
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    query_output['category'] = []
    for e in examples['category']:
        query_output['category'].append(e)

    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        left_prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        right_prompt_answer_ids = [151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198])+answer_ids
        query_output['labels'].append(labels)
        print(123123)

        print(img_path[idx])
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        # print(inputs['image_grid_thw'])
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        
    print(query_output['pixel_values'])
    return query_output


def instruct_ft_tokenize_qwen_fuction_v2_mmb_cn(examples, model, mem):
    
    img_path = []
    for i,e in enumerate(examples['question']):
        # print(examples[i])
        question = examples['question'][i]
        prompt = ""
        if examples['hint'][i] is not None:
            prompt = f"Hint: {examples['hint'][i]}\n"
        prompt+= f"{examples['question'][i]}\n"
        for option in ["A", "B", "C", "D"]:
            if examples[option][i] is not None:
                prompt+= f"{option}. {examples[option][i]}\n"
        prompt+= "请直接回答选项字母."



        # prompt = "The question is: " + examples['question'][i] + " "+ ("A: " + examples["A"][i] if examples["A"][i] else "A: None") + " "+ ("B: " + examples["B"][i] if examples["B"][i] else "B: None") + " "+ ("C: " + examples["C"][i] if examples["C"][i] else "C: None") + " "+ ("D: " + examples["D"][i] if examples["D"][i] else "D: None") + " "+ " 请直接回答选项字母。"
        # prompt+="Answer with the option's letter from the given choices directly."

        examples['question'][i] = prompt
        
        
        if examples["image"][i].isdigit():
            image = Image.open(os.path.join("/home/ypzheng/LMUData/images/MMBench", examples["image"][i])+".jpg")
        else:
            img_data = base64.b64decode(examples["image"][i])
            image_bytes = io.BytesIO(img_data)
            # 打开字节流，转换为 PIL 图像
            image = Image.open(image_bytes)
        if image.mode in ('RGBA', 'P', 'LA'):
            image = image.convert('RGB')
        img_path.append(image)
    # print(examples['question'])
#     for i,e in enumerate(examples['question']):
#         examples['question'][i]+= ' answer the question as short as possible, must within 3 words.'
# #    print(examples)

    # for i,e in enumerate(examples['question']):
    #     choice = "The choice are: "
    #     for _ in examples['choices'][i]:
    #         choice+=_
    #         choice+=", "
    #         examples['question'][i]+= choice+"please only answer a number, if the first choice is right, answer 0, if the second choice answer 1, and so on."
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+= ' please answer in one word.'
    # for i,e in enumerate(examples['question']):
    #     # examples['question'][i]+= " please answer yes or no."
    #     examples['question'][i]+= " please answer yes or no."
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    # img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        left_prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        right_prompt_answer_ids = [151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198])+answer_ids
        query_output['labels'].append(labels)
        print(123123)

        print(img_path[idx])
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        # print(inputs['image_grid_thw'])
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        
    print(query_output['pixel_values'])
    return query_output



def instruct_ft_tokenize_qwen_fuction_v2_gqa(examples, model, mem):
    
    img_path = []
    # for i,e in enumerate(examples['question']):
    #     # print(examples[i])
    #     question = examples['question'][i]
    #     prompt = ""
    #     # if examples['hint'][i] is not None:
    #     #     prompt = f"Hint: {examples['hint'][i]}\n"
    #     prompt+= f"{examples['question'][i]}\n"
    #     for option in ["A", "B", "C", "D"]:
    #         if examples[option][i] is not None:
    #             prompt+= f"{option}. {examples[option][i]}\n"
    #     prompt+= "Answer with the option's letter from the given choices directly."

    #     examples['question'][i] = prompt
        
        
    #     if examples["image"][i].isdigit():
    #         image = Image.open(os.path.join("/home/ypzheng/LMUData/images/MMBench", examples["image"][i])+".jpg")
    #     else:
    #         img_data = base64.b64decode(examples["image"][i])
    #         image_bytes = io.BytesIO(img_data)
    #         # 打开字节流，转换为 PIL 图像
    #         image = Image.open(image_bytes)
    #     if image.mode in ('RGBA', 'P', 'LA'):
    #         image = image.convert('RGB')
    #     img_path.append(image)
    # for i,e in enumerate(examples['image']):
    #     image = Image.open(os.path.join("/home/ypzheng/VLM_ICAE/data/gqa_testdev_images", examples["image"][i]))
    #     image = image.convert('RGB')
    #     img_path.append(image)
    # print(examples['question'])
#     for i,e in enumerate(examples['question']):
#         examples['question'][i]+= ' answer the question as short as possible, must within 3 words.'
# #    print(examples)

    # for i,e in enumerate(examples['question']):
    #     choice = "The choice are: "
    #     for _ in examples['choices'][i]:
    #         choice+=_
    #         choice+=", "
    #         examples['question'][i]+= choice+"please only answer a number, if the first choice is right, answer 0, if the second choice answer 1, and so on."
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+= ' please answer in one word.'
    # for i,e in enumerate(examples['question']):
    #     # examples['question'][i]+= " please answer yes or no."
    #     examples['question'][i]+= " Please think carefully and provide your thought process."
    img_path = examples['image']
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    # img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        left_prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        right_prompt_answer_ids = [151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198])+answer_ids
        query_output['labels'].append(labels)
        # print(123123)
        # img_path[idx] = img_path[idx].convert('RGB')
        # print(img_path[idx])
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        # print(inputs['image_grid_thw'])
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        
    # print(query_output['pixel_values'])
    return query_output


def instruct_ft_tokenize_qwen_fuction_v2_case(examples, model, mem):
    
    img_path = []

    for i,e in enumerate(examples['image']):
        image = Image.open(examples["image"][i])
        image = image.convert('RGB')
        img_path.append(image)
 
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    # img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        left_prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        right_prompt_answer_ids = [151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198])+answer_ids
        query_output['labels'].append(labels)
        print(123123)
        # img_path[idx] = img_path[idx].convert('RGB')
        print(img_path[idx])
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        # print(inputs['image_grid_thw'])
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        
    print(query_output['pixel_values'])
    return query_output

def instruct_ft_tokenize_qwen_fuction_v2(examples, model, mem):
    # print(examples['question'])
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+=' answer the question as short as possible, must within 3 words.'
#    print(examples)
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+=' please only answer yes or no.'
    import time
    start = time.process_time()
    # print(examples['question'])
    # print(examples['answer'])
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        left_prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]       
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        right_prompt_answer_ids = [151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]+answer_ids
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198])+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output


def instruct_ft_tokenize_llava_fuction(examples, model):
    # print(examples['question'])
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+=' answer the question as short as possible, must within 3 words.'
#    print(examples)
    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=500,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'],max_length=500, truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]+answer_ids
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        if isinstance(img_path[idx], Image.Image):
            image = img_path[idx]  # 已经是 Image 对象
        else:
            image = Image.open(img_path[idx])
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        image = image.convert('RGB')
        


        # Prepare for inference
        prompt = llava_processor.apply_chat_template(messages, add_generation_prompt=True)
        text = llava_processor(text=prompt,images=image,return_tensors="pt")
        # print(text)
        # print(text['pixel_values'].shape)
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output


def instruct_ft_tokenize_llava_fuction_case(examples, model):
    """Adapt the local case dataset to the existing LLaVA preprocessing path."""
    case_examples = dict(examples)
    case_examples['answer'] = examples['question']
    return instruct_ft_tokenize_llava_fuction(case_examples, model)

def instruct_ft_tokenize_llava_fuction_textvqa(examples, model):
    # print(examples['question'])
    examples['question'] =  []
    img_path = []
    for i,e in enumerate(examples['text']):
        examples['question'].append(e)
        image = Image.open(os.path.join("/home/ypzheng/LLaVA/playground/data/eval/textvqa/train_images", examples["image"][i]))
        
        img_path.append(image)
 
    query_output = model.tokenizer(examples['question'],max_length=1000,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    # img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        # if isinstance(img_path[idx], Image.Image):
        image = img_path[idx]  # 已经是 Image 对象
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # else:
            # image = Image.open(img_path[idx])
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        # print(text)
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        print(text['pixel_values'].shape)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output

import string
def instruct_ft_tokenize_llava_fuction_mmb(examples, model):
    # print(examples['question'])
    img_path = []
    for i,e in enumerate(examples['question']):
        # print(examples[i])
        question = examples['question'][i]
        hint = examples['hint'][i]
        if hint is not None:
            prompt = f"Hint: {hint}\n"
        prompt = ""
        # if examples['hint'][i] is not None:
        #     prompt = f"Hint: {examples['hint'][i]}\n"
        prompt+= f"{examples['question'][i]}\n"
        # for option in ["A", "B", "C", "D"]:
        #     if examples[option][i] is not None:
        #         prompt+= f"{option}. {examples[option][i]}\n"
        # 
        for option in ["A", "B", "C", "D"]:
            if examples[option][i] is not None:
                prompt+= f"{option}. {examples[option][i]}\n"
        # prompt+= "请直接回答选项字母."
        prompt+= "Answer with the option's letter from the given choices directly."

        examples['question'][i] = prompt
        
        
        if examples["image"][i].isdigit():
            image = Image.open(os.path.join("/home/ypzheng/LMUData/images/MMBench", examples["image"][i])+".jpg")
        else:
            img_data = base64.b64decode(examples["image"][i])
            image_bytes = io.BytesIO(img_data)
            # 打开字节流，转换为 PIL 图像
            image = Image.open(image_bytes)
        if image.mode in ('RGBA', 'P', 'LA'):
            image = image.convert('RGB')
        img_path.append(image)
 
    query_output = model.tokenizer(examples['question'],max_length=1000,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    # img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        # if isinstance(img_path[idx], Image.Image):
        image = img_path[idx]  # 已经是 Image 对象
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # else:
            # image = Image.open(img_path[idx])
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        # print(text)
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        print(text['pixel_values'].shape)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output


def instruct_ft_tokenize_llava_fuction_gqa(examples, model):
    # print(examples['question'])
    img_path = []
    for i,e in enumerate(examples['image']):
        image = Image.open(os.path.join("/home/ypzheng/VLM_ICAE/data/gqa_testdev_images", examples["image"][i]))
        image = image.convert('RGB')
        img_path.append(image)
 
    query_output = model.tokenizer(examples['text'],max_length=1000,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['text'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)


    # img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([ 29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        # if isinstance(img_path[idx], Image.Image):
        image = img_path[idx]  # 已经是 Image 对象
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # else:
            # image = Image.open(img_path[idx])
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        # print(text)
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        print(text['pixel_values'].shape)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output

def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result

def instruct_ft_tokenize_llava_fuction_mme(examples, model):
    print(examples['question'])
    for i,e in enumerate(examples['question']):
        examples['question'][i] = examples['question'][i].replace("Please answer yes or no.", "\nAnswer the question using a single word or phrase.")
    print(examples['question'])
    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)
    print(examples)
    img_path = examples['image']
    
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):  
        # if os.path.exists(os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples['question_id'][idx])):
        #     img_path[idx] = os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples['question_id'][idx]) 
        # else:
        #      img_path[idx] = os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples["category"][idx],"images", examples['question_id'][idx].split('/')[1])  
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]
        
        if isinstance(img_path[idx], Image.Image):
            image = img_path[idx]  # 已经是 Image 对象
        else:
            image = Image.open(img_path[idx])
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # image = image.convert('RGB')
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        # print(text)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output



def instruct_ft_tokenize_llava_fuction_mmvet(examples, model):
    # print(examples['question'])
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i] = examples['question'][i].replace("Please answer yes or no.", "\nAnswer the question using a single word or phrase.")
    # print(examples['question'])
    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)
    print(examples)
    img_path = examples['image']
    
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):  
        # if os.path.exists(os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples['question_id'][idx])):
        #     img_path[idx] = os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples['question_id'][idx]) 
        # else:
        #      img_path[idx] = os.path.join("/home/ypzheng/LLaVA/playground/data/eval/MME/MME_Benchmark_release_version",examples["category"][idx],"images", examples['question_id'][idx].split('/')[1])  
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]
        
        if isinstance(img_path[idx], Image.Image):
            image = img_path[idx]  # 已经是 Image 对象
        else:
            image = Image.open(img_path[idx])
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # image = image.convert('RGB')
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        # print(text)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output

def instruct_ft_tokenize_llava_fuction_sqa(examples, model):
    for i, q in enumerate(examples['question']):
        # 构造选项部分
        choices = examples['choices'][i]
        choices_text = "\n".join([f"{chr(65+j)}. {c}" for j, c in enumerate(choices)])  # A. xxx, B. xxx ...
        
        # 构造 prompt
        prompt = (
            f"Question: {q}\n"
            f"{choices_text}\n"
            "Answer with the option's letter from the given choices directly."
        )

        # 更新 question 字段（或创建新的字段）
        examples['question'][i] = prompt

    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['question'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        if isinstance(img_path[idx], Image.Image):
            image = img_path[idx]  # 已经是 Image 对象
        else:
            image = Image.open(img_path[idx])
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        # print(text)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output


def instruct_ft_tokenize_llava_fuction_pope(examples, model):
    # print(examples['question'])
    for i,e in enumerate(examples['question']):
        examples['question'][i]+=' please only answer yes or no.'
    # print(examples['question'])
    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    img_path = examples['image']
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['img_pad_ids'] = []
    query_output['left_prompt_ids'] = []
    query_output['right_prompt_answer_ids'] = []
    for idx in range(len(query_output['input_ids'])):    
        #    <s> USER:
        left_prompt_ids = [ 1,  3148,  1001, 29901, 29871]        
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        # 13: \n  319,  1799,  9047, 13566, 29901:ASSISTANT:
        right_prompt_answer_ids = [29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901]
        query_output['left_prompt_ids'].append(left_prompt_ids)
        query_output['right_prompt_answer_ids'].append(right_prompt_answer_ids)

        labels = [-100]*len([29871,13]+query_output['input_ids'][idx]+[319,  1799,  9047, 13566, 29901])+answer_ids
        query_output['labels'].append(labels)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": img_path[idx]},
                ],
            },
        ]

        if isinstance(img_path[idx], Image.Image):
            image = img_path[idx]  # 已经是 Image 对象
        else:
            image = Image.open(img_path[idx])
        
        image = image.convert('RGB')
        image = expand2square(image, tuple(int(x*255) for x in llava_processor.image_processor.image_mean))
        # Prepare for inference
        text = llava_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        text = llava_processor(text="aaa",images=image,return_tensors="pt")
        # print(text)
       
        query_output['pixel_values'].append(text['pixel_values'])
        query_output['img_pad_ids'].append(torch.full((576,),32000,dtype=torch.long))
        
    import time
    end = time.process_time()
    # print(f"bbb{len(query_output['pixel_values'])}")
    # print(end-start)
    return query_output

#qwen2vl 微调数据预处理
def instruct_ft_tokenize_qwen_fuction(examples, model, mem):
    # print(examples['question'])
    # for i,e in enumerate(examples['question']):
    #     examples['question'][i]+=' answer the question as short as possible, must within 3 words.'
#    print(examples)
    import time
    start = time.process_time()
    query_output = model.tokenizer(examples['question'],max_length=512,truncation=True, padding=False, return_attention_mask=False, add_special_tokens=False)
    answer_output =model.tokenizer(examples['answer'], truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)
    # query_output['category'] = []
    # for e in examples['category']:
    #     query_output['category'].append(e)

    img_path = examples['image']
    query_output['prompt_answer_ids'] = []
    query_output['labels'] = []
    query_output['pixel_values'] = []
    query_output['image_grid_thw'] = []
    query_output['img_pad_ids'] = []
    for idx in range(len(query_output['input_ids'])):
      
        # prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[model.ft_token_id]+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        prompt_ids = [151644, 8948,198,2610, 525,264,10950,17847,13,151645,198,151644,872,198,151652]+[mem[0]]*model.mem_size+[151653]+query_output['input_ids'][idx]+[151645,198,151644,77091,198]
        answer_ids = answer_output['input_ids'][idx] + [model.eos_id]
        query_output['prompt_answer_ids'].append(prompt_ids+answer_ids)
        labels = [-100]*len(prompt_ids)+answer_ids
        query_output['labels'].append(labels)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": img_path[idx],
                        "resized_height": 336,
                        "resized_width": 336,
                    }
                ],
            }
        ]

        # Prepare for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # print(text)
        text =text.split('<|vision_start|>')[1].split('<|vision_end|>')[0]
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # inputs = inputs.to("cuda")
        query_output['pixel_values'].append(inputs['pixel_values'])
        query_output['image_grid_thw'].append(inputs['image_grid_thw'])
        query_output['img_pad_ids'].append(inputs['input_ids'].squeeze(0))
    return query_output

# LLaVA2微调数据batch预处理
class DataCollatorForVLMPadding3:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()

    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]

     
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        # print(left_prompt_ids.shape)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
    
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1)  }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        assert padded_sequences.device.type == "cpu"

        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences    



# LLaVA2微调数据batch预处理
class DataCollatorForVLMPadding3_MME:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()

    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        answers = [example["answer"] for example in examples]
        # question_id = [example["question_id"] for example in examples]
        category = [example["category"] for example in examples]
     
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
    
    # , 
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1),"answer":answers   ,"category":category }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 


class DataCollatorForVLMPadding3_SQA:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()

    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        answers = [example["answer"] for example in examples]
        # question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
        choices = [example["choices"] for example in examples]
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
    
    # , ,"category":category
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1),"answer":answers ,"choices":choices   }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 

class DataCollatorForVLMPadding3_TextVQA:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()
            
    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        prompt = [example["text"] for example in examples]
        question_id = [example["question_id"] for example in examples]
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        print(len(img_pad_ids))
        print(img_pad_ids[0].shape)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
        print(pixel_values.shape)
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1) ,"prompt":prompt ,"question_id":question_id }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 

class DataCollatorForVLMPadding3_MMB:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()
            
    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        hint  = [example["hint"] for example in examples]
        # answers = [example["answer"] for example in examples]
        # # question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
     
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        print(len(img_pad_ids))
        print(img_pad_ids[0].shape)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
        print(pixel_values.shape)
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1) ,"hint":hint  }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 

class DataCollatorForVLMPadding3_GQA:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()
            
    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        # answers = [example["answer"] for example in examples]
        question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
     
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        print(len(img_pad_ids))
        print(img_pad_ids[0].shape)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
        print(pixel_values.shape)
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1) ,"question_id":question_id  }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 
    
class DataCollatorForVLMPadding3_MMVet:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):

        import time
        start = time.process_time()
            
    
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        # answers = [example["answer"] for example in examples]
        question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
     
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        print(len(img_pad_ids))
        print(img_pad_ids[0].shape)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        pixel_values = torch.stack(pixel_values)
        print(pixel_values.shape)
        batch = {"labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values.squeeze(1),"question_id":question_id  }
        end = time.process_time()
        # for key,v in batch.items():
        #     print(f"{key} shape:{v.shape}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences 

class DataCollatorForVLMPadding2:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):
        # print(123123123)
        import time
        start = time.process_time()
        # print(f"aaa{len(examples)}")
        # print(examples[0]["input_ids"])
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        prompt_answer_ids = [torch.tensor(example["prompt_answer_ids"], dtype=torch.long) for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        # answers = [example["answer"] for example in examples]
        # question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
        # choices = [example["choices"] for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        
        # print(image_grid_thw)
        # print(examples[0])
        image_grid_thw = [example["image_grid_thw"].squeeze(0) for example in examples]
        input_ids = self.dynamic_padding(input_ids, fill_value=self.pad_token_id)
        prompt_answer_ids = self.dynamic_padding(prompt_answer_ids, fill_value=self.pad_token_id)
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        # print(f"pixel_values shape: {np.array(pixel_values).shape}")
        # print(f"image_grid_thw shape: {np.array(image_grid_thw).shape}")
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)
        # "question_id":question_id ,   ,"choices":choices , 
        # print(input_ids.shape) ,   , ,"answer":answers v,"answer":answers , "category":category
        batch = {"input_ids": input_ids, "labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"prompt_answer_ids": prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values,"image_grid_thw":image_grid_thw   }
        end = time.process_time()
        # print(f"loaddatatime:{end-start}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        # for x in sequences:
        #     print(len(x))
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences    
    
import numpy as np             
class DataCollatorForVLMPadding:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):
        import time
        start = time.process_time()
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [example["img_pad_ids"] for example in examples]
        prompt_answer_ids = [torch.tensor(example["prompt_answer_ids"], dtype=torch.long) for example in examples]
        pixel_values = [example["pixel_values"] for example in examples]
        # print(image_grid_thw)
        image_grid_thw = [example["image_grid_thw"].squeeze(0) for example in examples]
        input_ids = self.dynamic_padding(input_ids, fill_value=self.pad_token_id)
        prompt_answer_ids = self.dynamic_padding(prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        # print(f"pixel_values shape: {np.array(pixel_values).shape}")
        # print(f"image_grid_thw shape: {np.array(image_grid_thw).shape}")
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)
        batch = {"input_ids": input_ids, "labels": labels, "prompt_answer_ids": prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values,"image_grid_thw":image_grid_thw}
        end = time.process_time()
        # print(f"loaddatatime:{end-start}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        # for x in sequences:
        #     print(len(x))
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences    



class DataCollatorForDynamicPadding:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):
        
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        prompt_answer_ids = [torch.tensor(example["prompt_answer_ids"], dtype=torch.long) for example in examples]
        input_ids = self.dynamic_padding(input_ids,self.pad_token_id)
        prompt_answer_ids = self.dynamic_padding(prompt_answer_ids,self.pad_token_id)
        labels = self.dynamic_padding(labels)
        batch = {"input_ids": input_ids, "labels": labels, "prompt_answer_ids": prompt_answer_ids}
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        # for x in sequences:
        #     print(len(x))
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences
    


class DataCollatorForVLMPadding2_GQA:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):
        # print(123123123)
        import time
        start = time.process_time()
        # print(examples[0]["input_ids"])
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [torch.tensor(example["img_pad_ids"]) for example in examples]
        prompt_answer_ids = [torch.tensor(example["prompt_answer_ids"], dtype=torch.long) for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        # answers = [example["answer"] for example in examples]
        # question_id = [example["question_id"] for example in examples]
        # category = [example["category"] for example in examples]
        # choices = [example["choices"] for example in examples]
        pixel_values = [torch.tensor(example["pixel_values"]) for example in examples]
        
        # print(image_grid_thw)
        # print(examples[0])
        image_grid_thw = [torch.tensor(example["image_grid_thw"]).squeeze(0) for example in examples]
        input_ids = self.dynamic_padding(input_ids, fill_value=self.pad_token_id)
        prompt_answer_ids = self.dynamic_padding(prompt_answer_ids, fill_value=self.pad_token_id)
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        # print(f"pixel_values shape: {np.array(pixel_values).shape}")
        # print(f"image_grid_thw shape: {np.array(image_grid_thw).shape}")
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)
        #  ,  ,"question_id":question_id   , "category":category ,"choices":choices , ,"answer":answers  ,"question_id":question_id
        batch = {"input_ids": input_ids, "labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"prompt_answer_ids": prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values,"image_grid_thw":image_grid_thw  }
        end = time.process_time()
        # print(f"loaddatatime:{end-start}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        # for x in sequences:
        #     print(len(x))
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences    





class DataCollatorForVLMPadding2_Case:
    def __init__(self, pad_token_id, pad_to_multiple_of=None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
    def __call__(self, examples):
        # print(123123123)
        import time
        start = time.process_time()
        # print(examples[0]["input_ids"])
        input_ids = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        img_pad_ids = [torch.tensor(example["img_pad_ids"]) for example in examples]
        prompt_answer_ids = [torch.tensor(example["prompt_answer_ids"], dtype=torch.long) for example in examples]
        left_prompt_ids = [torch.tensor(example["left_prompt_ids"], dtype=torch.long) for example in examples]
        right_prompt_answer_ids = [torch.tensor(example["right_prompt_answer_ids"], dtype=torch.long) for example in examples]
        # answers = [example["answer"] for example in examples]
      
        # category = [example["category"] for example in examples]
        # choices = [example["choices"] for example in examples]
        pixel_values = [torch.tensor(example["pixel_values"]) for example in examples]
        
        # print(image_grid_thw)
        # print(examples[0])
        image_grid_thw = [torch.tensor(example["image_grid_thw"]).squeeze(0) for example in examples]
        input_ids = self.dynamic_padding(input_ids, fill_value=self.pad_token_id)
        prompt_answer_ids = self.dynamic_padding(prompt_answer_ids, fill_value=self.pad_token_id)
        left_prompt_ids = self.dynamic_padding(left_prompt_ids, fill_value=self.pad_token_id)
        right_prompt_answer_ids = self.dynamic_padding(right_prompt_answer_ids, fill_value=self.pad_token_id)
        labels = self.dynamic_padding(labels,-100)
        img_pad_ids = self.dynamic_padding(img_pad_ids)
        # print(f"pixel_values shape: {np.array(pixel_values).shape}")
        # print(f"image_grid_thw shape: {np.array(image_grid_thw).shape}")
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)
        #  ,  ,"question_id":question_id   , "category":category ,"choices":choices , ,"answer":answers
        batch = {"input_ids": input_ids, "labels": labels,"left_prompt_ids":left_prompt_ids, "right_prompt_answer_ids":right_prompt_answer_ids,"prompt_answer_ids": prompt_answer_ids,"img_pad_ids":img_pad_ids,"pixel_values":pixel_values,"image_grid_thw":image_grid_thw  }
        end = time.process_time()
        # print(f"loaddatatime:{end-start}")
        return batch
    def dynamic_padding(self, sequences, fill_value=-100):
        max_length = max(len(x) for x in sequences)
        # for x in sequences:
        #     print(len(x))
        if self.pad_to_multiple_of:
            max_length = ((max_length - 1) // self.pad_to_multiple_of + 1) * self.pad_to_multiple_of
        padded_sequences = torch.full((len(sequences), max_length), fill_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            padded_sequences[i, :len(seq)] = seq
        return padded_sequences    
