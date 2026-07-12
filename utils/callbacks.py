from transformers import TrainerCallback
from tqdm import tqdm
import torch
import json
from transformers.cache_utils import DynamicCache
class MyCallback(TrainerCallback):
    def __init__(self,step_interval=100):
        super().__init__()
        self.step_interval = step_interval

    def on_step_end(self,args,state,control,model=None,tokenizer=None,**kwargs):

        if state.global_step%self.step_interval==0:
            lines = ["hello, how are you?"]
            device = "cuda"
            with torch.no_grad():
                with open("tmp.out", "w") as f:

                    for line in tqdm(lines):
                        # Tokenize input text
                        tokenized_text = model.tokenizer(line, truncation=True,
                                                    max_length=512, padding=False,
                                                    return_attention_mask=False)
                        # Generate compressed outputs
                        input_ids = torch.LongTensor([tokenized_text['input_ids']]).to(device)
                        memory_slots = model._compress(input_ids)
                        
                        # prompt_output = model.tokenizer(data['prompt'], add_special_tokens=False, padding=False)
                        prompt_ids = torch.LongTensor([[model.ae_token_id]]).to(device)

                        prompt_answer_embs = model.tokens_to_embeddings(prompt_ids)
                        memory_slots = memory_slots.to(prompt_answer_embs)
                                    
                        # Concatenate and clone input embeddings
                        decoder_input_embeddings = torch.cat((memory_slots.unsqueeze(0), prompt_answer_embs), dim=1)
                        output = decoder_input_embeddings.clone()

                        generate_text = []
                        past_key_values = DynamicCache()

                        # Generate text output
                        for i in range(512):
                            with model.icae.disable_adapter():   # no independent decoder; use self.icae
                                out = model.icae(inputs_embeds=output, past_key_values=past_key_values, use_cache=True)
                            logit = out.logits[:, -1, :model.vocab_size-1]
                            past_key_values = out.past_key_values

                            next_token_id = torch.argmax(logit, dim=-1)
                            # print(next_token_id)
                            
                            if next_token_id.item() == 2:   # eos
                                break

                            output = model.icae.get_base_model().model.embed_tokens(next_token_id).unsqueeze(1).to(device)
                            generate_text.append(next_token_id.item())

                        generated_text = model.tokenizer.decode(generate_text)

                        # Structure output data
                        output_ = {
                            "output": generated_text
                        }
                        print(f"generated_text:{generated_text} end...")
                        f.write(json.dumps(output_) + "\n")
            

