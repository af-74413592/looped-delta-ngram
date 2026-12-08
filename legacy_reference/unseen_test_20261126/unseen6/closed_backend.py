"""Frozen empty-memory control. The renderer receives only the public question."""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from common import V8, V103, read

src8=read(V8/'source.json')['source']
sys.path[:0] = [src8+'/scripts',src8+'/src']
bucket_text,=V103.glob('source_*/src/bucket_delta/text.py')
sys.path.insert(0,str(bucket_text.parents[1]))
from v6_readout_contract import question_prompt
from bucket_delta.text import question_prompt as bucket_prompt

class Closed:
    def __init__(self,arm):
        self.arm=arm
        path=read(V8/f'config_{arm}.json')['model']
        assert path==read(V103/f'config_formal_{arm}.json')['model_path']
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
        self.model=AutoModelForCausalLM.from_pretrained(path,device_map={'':'cuda:0'},torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True).eval()
        self.eos=self.tok.eos_token_id
        assert self.eos==self.tok.convert_tokens_to_ids('<|im_end|>')
        self.cfg=GenerationConfig(max_new_tokens=256,do_sample=False,num_beams=1,eos_token_id=self.eos,
                                  pad_token_id=self.tok.pad_token_id,use_cache=True)
        native=self.model._prepare_generation_config
        def checked(*args,**kwargs):
            cfg,kw=native(*args,**kwargs)
            assert cfg.get_generation_mode().value=='greedy_search' and cfg.max_new_tokens==256
            assert cfg.do_sample is False and cfg.num_beams==1
            return cfg,kw
        self.model._prepare_generation_config=checked
        self.receipt=dict(mode='greedy_search',max_new_tokens=256,verification='effective HF generation config per batch',
                          model=path, arm=arm, checkpoint_sha256=None)

    def tokens(self,text):
        value=question_prompt(self.tok,text,arm=self.arm)
        assert value==bucket_prompt(self.tok,text,arm=self.arm)
        return self.tok.encode(value,add_special_tokens=False,truncation=False)

    @torch.inference_mode()
    def batch(self,ids):
        assert max(map(len,ids))+256<=self.model.config.max_position_embeddings
        inp=self.tok.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
        output=self.model.generate(**inp,generation_config=self.cfg,use_model_defaults=False,
                                   do_sample=False,num_beams=1)[:,inp.input_ids.shape[1]:].tolist()
        results=[]
        for row in output:
            completed=self.eos in row
            tokens=row[:row.index(self.eos)] if completed else row
            assert completed or len(tokens)==256
            results.append(dict(text=self.tok.decode(tokens,skip_special_tokens=True),completed=completed,
                      n_generated=len(tokens),prompt_tokens=len(ids[len(results)])))
        return results

    def close(self):
        del self.model

def load(arm):
    return Closed(arm)
