from dataclasses import dataclass
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers import AutoTokenizer,GenerationConfig
from transformers import AutoModelForCausalLM
from fastapi import Request as HTTRequest
from fastapi import FastAPI
from fastapi.responses import JSONResponse,StreamingResponse
from collections import OrderedDict
import torch
import math

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE=True
except:
    FLASH_ATTN_AVAILABLE=False
    
    
@dataclass
class Congig:
    model:str
    dtype:torch.dtype=torch.bfloat16
    max_model_len=4096
    attention_backend:str="flash_attn"
    
    max_num_bached_tokens:int=2048
    gpu_memory_utilization:float=0.85 
    enable_prfix_caching:bool=True
    use_cuda_graphs:bool=True
    seed:int =0 
    
    block_size:int=0 
    max_num_seq:int=128 
    
    def __post__init(self):
        if self.attention_backend=="flash_attn" and not FLASH_ATTN_AVAILABLE:
            Warning.warn("flash_attention not available default to torch")
            self.attention_backend="torch"
            
        if self.block_size==0:
            self.block_size=256 if self.attention_backend=="flash_attn" else 16
            
            
        if self.attention_backend=="torch":
            self.use_cuda_graphs=False
            
@dataclass
class SamplingParams:
    temperature:float=1.0
    top_p:float=1.0
    top_k:int=-1
    max_tokens:int=64
    ignore_eos:bool=False
    
    forced_token_ids:list[int]|None =None
    return_logprobs:bool=False
    
class Request:
    def __init__(self, 
                 request_id: str, 
                 prompt_ids: list[int], 
                 params: SamplingParams):

        self.request_id = request_id
        self.prompt_len = len(prompt_ids)

        # prompt + generated so far
        self.token_ids = list(prompt_ids) 
        self.params = params

        # how many of those tokens already have K/V written
        self.num_computed_tokens = 0

        # async scheduling. We will run the scheduler for step n+1 while the GPU
        # is running step n. This means the new token from step n hasnt arrived yet
        # so we keep a placeholder. the pending_row tells us which row in that
        # steps sampled tokens it is in
        self.pending = 0
        self.pending_row = -1

        # this requests page table (what blocks contain the KV cache
        # for this specific request?)
        self.block_ids: list[int] = []


        # One has per full block, for prefix reuse
        self.block_hashes: list[int] = [] 
        self.num_cached_tokens = 0 # prefix-cache hits at admission
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

        # some metadata about the request if it was preempted or chunk prefilled
        self.was_preempted = False
        self.was_chunked_prefill = False

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        # everything after the prompt is what was generated
        return self.token_ids[self.prompt_len:]
        
class KVcacheManager:
    def __init__(self,num_blocks,block_size,enable_caching):
        self.block_size=block_size,
        self.enable_caching=enable_caching
        
        self.ref_cnt=[0]*num_blocks
        
        self.block_hash:list[int|None]=[None]*num_blocks
        
        
        self.free:OrderedDict[int,None]=OrderedDict((i,None) for i in range(1,num_blocks))
        
        self.hash_to_block:dict[int,int]={}
        
        
    @property
    def num_free(self):
        return len(self.free) 
    
    def _update_hashes(self,req):
        bs=self.block_size
        while len(req.block_hashes)<req.num_tokens//bs:
            i=len(req.block_hashes)
            parent=req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(hash((parent, tuple(req.token_ids[i*bs:(i+1)*bs]))))
        
        
    def find_cached_prefix(self,req):
        if not self.enable_caching:
            return []
        
        self._update_hashes(req)
        
        max_blocks=(req.num_tokens-1)//self.block_size
        hits=[]
        for h in req.block_hashes[:max_blocks]:
            b=self.hash_to_block.get(h) 
            if b is None:
                break
            hits.append(b) 
            
        return hits
    def allocate(self,req,num_new_tokens,cached):
        total=(
            req.num_computed_tokens 
            + len(cached)*self.block_size
            +num_new_tokens
        )
        total_needed_block=math.ceil(total//self.block_size)
    
    
            
    
    

            
    
 