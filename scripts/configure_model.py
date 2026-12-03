"""Зафиксировать уже установленную локальную модель; загрузок из сети нет."""
import argparse
import json
from pathlib import Path
from model_api import fingerprint, runtime_version, request, verify_weights

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--model',default='blindspot-local')
parser.add_argument('--output',type=Path,default=Path('models/local.json'))
args=parser.parse_args()
models=request('/api/v1/models')['models']
model=next(m for m in models if any(i['id']==args.model for i in m.get('loaded_instances',[])))
instance=next(i for i in model['loaded_instances'] if i['id']==args.model)
verify_weights(model,args.weights)
language={'model':args.model,'model_key':model['key'],'sha256':fingerprint(args.weights),
          'runtime':runtime_version(),'context_tokens':instance['config']['context_length']}
if 'reasoning' in model.get('capabilities',{}):
    language['reasoning']='off'
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps({'weights_dir':str(args.weights.resolve()),'language':language},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'language':language},ensure_ascii=False,indent=2))
