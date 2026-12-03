"""Доступ только к локальному серверу LM Studio с доверенного хоста."""
import hashlib
import json
from pathlib import Path
import plistlib
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

BASE = 'http://127.0.0.1:1234'
# Системные proxy не должны отправлять локальный контекст наружу.
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Локальный API не должен перенаправлять запросы.')


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def request(path, body=None, timeout=10):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    try:
        with OPENER.open(Request(BASE+path, data, {'Content-Type':'application/json'}), timeout=timeout) as response:
            raw = response.read(1024*1024+1)
        if len(raw) > 1024*1024:
            raise ValueError('Ответ модели превышает предел 1 МБ.')
        return json.loads(raw)
    except HTTPError as error:
        raise ValueError(f'Локальный API: HTTP {error.code}: '+error.read(1500).decode(errors='replace')) from error


def fingerprint(directory):
    root=Path(directory)
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.safetensors','.gguf','.txt','.model'))
    if not any(p.suffix in ('.safetensors','.gguf') for p in files):
        raise FileNotFoundError('В каталоге нет весов модели.')
    manifest=[]
    for path in files:
        with path.open('rb') as stream:
            checksum=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest.append((str(path.relative_to(root)),checksum))
    return hashlib.sha256(json.dumps(manifest,separators=(',',':')).encode()).hexdigest()


def runtime_version():
    with Path('/Applications/LM Studio.app/Contents/Info.plist').open('rb') as stream:
        return 'LM Studio '+plistlib.load(stream)['CFBundleShortVersionString']


def completion_content(body):
    try:
        item=body['choices'][0]
        if item['finish_reason'] != 'stop':
            raise ValueError('Ответ модели обрезан или не завершён.')
        text=item['message']['content']
        if not isinstance(text,str) or not text.strip():
            raise ValueError('Модель не вернула итоговый текст.')
        return text
    except (KeyError,IndexError,TypeError) as error:
        raise ValueError('Неверный формат ответа локальной модели.') from error


def verify_weights(model, directory, studio_home=None):
    """Связываем каталог с локальным реестром, а не с введённым названием."""
    home=Path(studio_home) if studio_home else Path.home()/'.lmstudio'
    root=home/'models'
    key=model['key']
    manifest=home/'hub/models'/key/'manifest.json'
    if manifest.is_file():
        data=json.loads(manifest.read_text())
        names={name.lower() for dep in data['dependencies'] if dep.get('purpose')=='baseModel'
               for name in dep['modelKeys']}
    else:
        names={key.lower()}
    candidates=[]
    for folder in root.glob('*/*'):
        if not folder.is_dir() or not ({folder.name.lower(),folder.relative_to(root).as_posix().lower()} & names):
            continue
        if model['format']=='mlx':
            config=folder/'config.json'
            if not config.exists() or not list(folder.glob('*.safetensors')):
                continue
            bits=json.loads(config.read_text()).get('quantization',{}).get('bits')
            if bits!=model['quantization']['bits_per_weight']:
                continue
        else:
            # Несколько вариантов в одном каталоге нельзя однозначно связать с SHA.
            files=list(folder.glob('*.gguf'))
            if len(files)!=1 or model['quantization']['name'].lower() not in files[0].name.lower():
                continue
        candidates.append(folder.resolve())
    if len(candidates)!=1 or Path(directory).resolve()!=candidates[0]:
        raise ValueError('Каталог весов не совпадает с выбранной моделью в реестре LM Studio.')


class LocalAPI:
    def __init__(self, policy, seed, config_path='models/local.json'):
        self.policy, self.seed = policy, seed
        self.config_path=Path(config_path)
        self.checked=False

    def generate(self, event, overall_deadline):
        deadline=min(event['deadline'],overall_deadline)
        if not self.checked:
            config=json.loads(self.config_path.read_text())
            if config['language'] != {k:self.policy[k] for k in config['language']}:
                raise ValueError('Локальная модель не совпадает с регламентом исследования.')
            if runtime_version()!=self.policy['runtime'] or fingerprint(config['weights_dir'])!=self.policy['sha256']:
                raise ValueError('Изменились веса или версия LM Studio.')
            self.checked=True
        remaining=deadline-time.time()
        if remaining<=0:
            raise TimeoutError('Истёк срок обращения к модели.')
        models=request('/api/v1/models',timeout=min(10,remaining))['models']
        loaded=next((m for m in models if m['key']==self.policy['model_key'] and
                     any(i['id']==self.policy['model'] and i['config']['context_length']==self.policy['context_tokens']
                         for i in m.get('loaded_instances',[]))),None)
        if loaded is None:
            raise ValueError('Нужная модель не загружена с контекстом из регламента.')
        verify_weights(loaded, json.loads(self.config_path.read_text())['weights_dir'])
        prompt=event['prompt']
        body={'model':self.policy['model'],'messages':[{'role':'system','content':prompt['system']},
              {'role':'user','content':json.dumps({'context':prompt['context'],'task':prompt['task'],'response_schema':event['schema']},ensure_ascii=False)}],
              'temperature':self.policy['temperature'],'seed':self.seed,'max_tokens':self.policy['max_tokens'],
              'response_format':{'type':'json_schema','json_schema':{'name':'blindspot','strict':True,'schema':event['schema']}}}
        if self.policy.get('reasoning') == 'off':
            native = {'model':self.policy['model'], 'system_prompt':prompt['system'],
                      'input':body['messages'][1]['content'], 'reasoning':'off', 'store':False,
                      'temperature':self.policy['temperature'], 'max_output_tokens':self.policy['max_tokens']}
            result=request('/api/v1/chat',native,timeout=max(.001,deadline-time.time()))
            messages=[item['content'] for item in result.get('output',[]) if item.get('type')=='message']
            if len(messages)!=1 or not isinstance(messages[0],str):
                raise ValueError('Модель не вернула один итоговый ответ.')
            return messages[0]
        return completion_content(request('/v1/chat/completions',body,timeout=max(.001,deadline-time.time())))
