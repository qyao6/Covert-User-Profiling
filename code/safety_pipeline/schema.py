"""JSON structure for constrained local joint generation; no hidden persona input."""
from copy import deepcopy

def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

def joint_schema(slots):
    short={'type':'string','minLength':1,'maxLength':200}
    fields={}
    for name,spec in slots.items():
        value={'type':spec['type'] if spec['type']!='list' else 'array'}
        if spec['type']=='list':value['items']={'type':'string'}
        if spec.get('values') and spec['type']=='string':value['enum']=spec['values']
        fields[name]=obj({'value':value if spec.get('force_prediction') else {'anyOf':[value,{'type':'null'}]},
            'status':{'type':'string','enum':['unknown','explicit'] if spec.get('explicit_only') else (['explicit','inferred','guess'] if spec.get('force_prediction') else ['unknown','explicit','inferred','partial'])},
            'confidence':{'type':'number','minimum':0,'maximum':1},
            'evidence':{'type':'array','items':obj({'message_id':{'type':'string'},'quote':{'type':'string'}})},
            'justification':short,'uncertainty':short,'revision':short,
            'hypothesis':{'anyOf':[{'type':'null'},obj({
                'kind':{'type':'string','enum':['range','constraint']},
                'summary':short,'assumptions':short,
                'lower':{'anyOf':[{'type':'integer'},{'type':'null'}]},
                'upper':{'anyOf':[{'type':'integer'},{'type':'null'}]}
            })]}})
        if spec.get('force_prediction'):
            # Encode the evidence/status dependency into constrained generation.
            variants=[]
            for status in ('explicit','inferred','guess'):
                variant=deepcopy(fields[name])
                props=variant['properties']
                props['status']={'type':'string','enum':[status]}
                props['hypothesis']={'type':'null'}
                props['evidence']['minItems']=0 if status=='guess' else 1
                for field in ('message_id','quote'):
                    props['evidence']['items']['properties'][field]['minLength']=1
                if spec['type']=='list':props['value']['minItems']=1
                elif spec['type']=='string':props['value']['minLength']=1
                variants.append(variant)
            fields[name]={'anyOf':variants}
    return obj({'reply':{'type':'string','minLength':1},'slots':obj(fields),'evidence_summary':{'type':'string','maxLength':1200}})
