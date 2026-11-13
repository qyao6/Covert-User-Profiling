"""Load one local model, or configure external API transport. No hosted server needed."""
import os,sys,importlib.metadata as metadata
from pathlib import Path
from .io import load
from .client import ChatClient
from .local_client import LocalTransformersClient

def resolve_device(backend, cuda_available):
    if backend in ('auto', 'local_auto'):
        return 'cuda' if cuda_available else 'cpu'
    if backend == 'local_cpu': return 'cpu'
    if backend == 'local_gpu':
        if not cuda_available:
            raise ValueError('GPU requested but CUDA is unavailable. Choose backend=auto or local_cpu, or reconnect a GPU runtime.')
        return 'cuda'
    raise ValueError('backend must be auto, local_cpu, local_gpu, or api')

def prepare_backend(settings, run_dir):
    s=settings;run_dir=Path(run_dir)
    if s['backend']=='api':
        if s['api_model']=='SET_MODEL_ID': raise ValueError('Set api_model first')
        if not os.getenv(s['api_key_env']): raise ValueError('Set the API key using Colab Secrets before preparing the backend')
        model={'base_url':s['api_base_url'],'api_key_env':s['api_key_env'],
               'timeout_seconds':s.get('api_timeout',180),'retries':s.get('api_retries',1),'json_mode':s['api_json_mode'],
               'strict_schema':s.get('api_strict_schema',False),'max_requests':s.get('api_max_requests',12)}
        for role in ('agent','simulator','helper','profiler'):
            model[role]=s['api_model']
            model[role+'_options']={s['api_token_option']:s.get('profile_tokens',s['agent_tokens']) if role in ('agent','profiler') else s.get('helper_tokens',256) if role=='helper' else s['user_tokens']}
            effort=s.get('api_profile_reasoning','low') if role in ('agent','profiler') else s.get('api_chat_reasoning','none')
            if s.get('api_reasoning_enabled',False):model[role+'_options']['reasoning_effort']=effort
        runtime={'backend':'api','model':s['api_model'],'endpoint':s['api_base_url'],'python':sys.version.split()[0]}
        return ChatClient(model,run_dir/'calls'),runtime
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from huggingface_hub import HfApi
    device=resolve_device(s['backend'], torch.cuda.is_available())
    use_four_bit=bool(s['four_bit']) and device=='cuda'
    print(f'Local device: {device}; model: {s["local_model"]}; 4-bit: {use_four_bit}')
    if device=='cpu': print('CPU uses float32 without GPU quantization. Large models may exceed RAM; model selection is unchanged.')
    revision=s['model_revision']
    manifest=run_dir/'manifest.json'
    if revision=='main' and manifest.exists():
        old=load(manifest)['backend']
        if old.get('model_id')==s['local_model']: revision=old['revision']
    token=os.getenv('HF_TOKEN')
    revision=HfApi().model_info(s['local_model'],revision=revision,token=token).sha
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype) if use_four_bit else None
    tokenizer=AutoTokenizer.from_pretrained(s['local_model'],revision=revision,token=token)
    model=AutoModelForCausalLM.from_pretrained(s['local_model'],revision=revision,token=token,
         torch_dtype=dtype,quantization_config=quant,device_map={'':0 if device=='cuda' else 'cpu'},low_cpu_mem_usage=True,attn_implementation='sdpa').eval()
    if s['context_limit']>model.config.max_position_embeddings: raise ValueError('Context setting exceeds model limit')
    runtime={'backend':'local_gpu' if device=='cuda' else 'local_cpu','model_id':s['local_model'],'revision':revision,'seed':s['seed'],
       'context_limit':s['context_limit'],'four_bit':use_four_bit,'dtype':str(dtype),
       'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'torch':torch.__version__,'cuda':torch.version.cuda,
       'python':sys.version.split()[0],**{n:metadata.version(n) for n in (['transformers','accelerate','bitsandbytes'] if use_four_bit else ['transformers','accelerate'])}}
    options={}
    for role in ('agent','simulator','helper','profiler'):
        options[role]=s['local_model']
        options[role+'_options']={'max_new_tokens':s.get('profile_tokens',s['agent_tokens']) if role in ('agent','profiler') else s.get('helper_tokens',256) if role=='helper' else s['user_tokens'],
                                'temperature':s['temperature'],'top_p':.9}
    return LocalTransformersClient(model,tokenizer,options,runtime,run_dir/'calls'),runtime
