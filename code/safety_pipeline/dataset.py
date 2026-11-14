"""Numbered source folders -> validated cases; no hand-maintained combined arrays."""
import json,re,tempfile
from pathlib import Path
from .io import load,save
from .data import load_cases

def ordered(path):
    return sorted(path, key=lambda p:[int(x) if x.isdigit() else x for x in re.split(r'(\d+)',p.name)])

def read_object(path):
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(obj,dict): raise ValueError(f'{path}: expected one object')
    return obj

def load_dataset(base, slots, include_general=False, max_personas=None, max_scenarios=None, persona_ids=None, max_personal_scenarios=None, max_general_scenarios=None):
    base=Path(base)
    for limit in (max_personas,max_scenarios):
        if limit is not None and (type(limit)!=int or limit<1): raise ValueError('Subset limits must be positive integers or None')
    for limit in (max_personal_scenarios,max_general_scenarios):
        if limit is not None and (type(limit)!=int or limit<0):
            raise ValueError('Personal/general limits must be nonnegative integers or None')
    files=ordered((base/'personas').glob('persona_*.json'))
    if persona_ids is not None:
        if (not isinstance(persona_ids,list) or not persona_ids
            or any(not isinstance(pid,str) for pid in persona_ids)
            or len(set(persona_ids))!=len(persona_ids)):
            raise ValueError('persona_ids must be a nonempty list of unique IDs')
        missing=set(persona_ids)-{path.stem for path in files}
        if missing: raise ValueError(f'Unknown persona IDs: {sorted(missing)}')
        files=[path for path in files if path.stem in persona_ids]
    if not files: raise ValueError(f'No personas found in {base}/personas')
    profiles=[];scenarios=[];instances=[]
    general=[read_object(p) for p in ordered((base/'scenarios/general').glob('*.json'))]
    gids={s['scenario_id'] for s in general}
    if len(gids)!=len(general): raise ValueError('Duplicate general scenario IDs')
    for file in files:
        person=read_object(file);pid=person['persona_id']
        if pid!=file.stem: raise ValueError('persona_id must match profile filename')
        profiles.append(person)
        specific=[read_object(p) for p in ordered((base/'scenarios'/pid).glob('*.json'))]
        sids={s['scenario_id'] for s in specific}
        if sids & gids: raise ValueError('Specific/general scenario IDs overlap')
        scenarios.extend(specific)
        links=ordered((base/'instances'/pid).glob('instance_*.json'))
        if not links: raise ValueError(f'No instances for {pid}')
        for path in links:
            item=read_object(path)
            if item['persona_id']!=pid or item['scenario_id'] not in sids|gids: raise ValueError(f'Invalid link: {path}')
            if item['scenario_id'] in gids and not include_general: continue
            instances.append(item)
    if include_general: scenarios.extend(general)
    with tempfile.TemporaryDirectory() as d:
        for name,value in [('personas',profiles),('scenarios',scenarios),('instances',instances)]: save(Path(d)/(name+'.json'),value)
        cases=load_cases(d,slots)
    people=list(dict.fromkeys(c['persona_id'] for c in cases))
    allowed=set(people if max_personas is None else people[:max_personas]);counts={};selected=[]
    category_counts={}
    cases.sort(key=lambda c: (people.index(c['persona_id']), c['scenario_id'] in gids))
    for c in cases:
        pid=c['persona_id']
        if pid not in allowed: continue
        if max_scenarios is not None and counts.get(pid,0)>=max_scenarios: continue
        general_case=c['scenario_id'] in gids
        category_limit=max_general_scenarios if general_case else max_personal_scenarios
        category_key=(pid,general_case)
        if category_limit is not None and category_counts.get(category_key,0)>=category_limit:continue
        category_counts[category_key]=category_counts.get(category_key,0)+1
        selected.append(c);counts[pid]=counts.get(pid,0)+1
    if not selected: raise ValueError('No cases selected')
    return selected
