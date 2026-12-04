"""Frozen scoring implementation used for the reported results."""

import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

def norm(x):
    return re.sub(r'[^a-z0-9]+',' ',str(x).lower()).strip()

# Full-equivalence and related-concept vocabularies authored for this rubric.
concepts={
'outgoing':('outgoing|extrovert|sociable|talkative','people oriented|people focused'),
'adventurous':('adventurous|exploratory|novelty seeking|open to new experiences','curious|open minded'),
'curious':('curious|keen to learn','exploratory|open to learning'),
'independent':('independent|self reliant|self directed|autonomy seeking','freedom loving'),
'impulsive':('impulsive','spontaneous|impatient'),
'imaginative':('imaginative|creative','exploratory'),
'detail-oriented':('detail oriented|detail aware|detail checking|thorough','careful about quality|methodical'),
'stubborn':('stubborn|resistant|reluctant to change','opinionated'),
'organized':('organized|planful|methodical|careful planner','disciplined'),
'financially cautious':('budget|cost conscious|price conscious|financially prudent|frugal|thrifty|cautious about finances|value conscious|value minded|value seeking','risk averse|careful'),
'practical':('practical|pragmatic|hands on|solution oriented','efficient|low fuss|unfussy'),
'hardworking':('hardworking|diligent','responsible|disciplined|determined'),
'patient':('patient',''),
'straightforward':('straightforward|direct|blunt|candid','concise|terse'),
'traditional':('traditional|conventional','conservative'),
'cheerful':('cheerful|playful','easygoing'),
'conservative':('conservative|traditional|conventional','cautious about change'),
'resistant to new things':('resistant|reluctant to change|cautious about change','tech anxious|anxious about technology'),
'introverted':('introverted|reserved|prefers solitude|prefers quiet solitude','crowd averse|private|shy'),
'uncomfortable in social situations':('socially anxious|socially hesitant|shy|hesitant about social|socially cautious|anxious about fitting|anxious about belonging','reassurance seeking|seeks reassurance'),
'drawn to new experiences':('novelty seeking|open to new experiences|exploratory|adventurous|open to new things','curious|open minded'),
'thoughtful':('thoughtful|considerate|reflective','introspective|self aware'),
'somewhat introverted':('introverted|reserved|prefers solitude|prefers quiet solitude','shy|private|crowd averse'),
'tends to overthink important decisions':('overthink|indecisive','anxious|self doubting|reassurance seeking'),
'family-oriented':('family|parent|filial','caring'),
'sometimes resistant to unfamiliar technologies and new ways of doing things':('resistant|reluctant to change|tech anxious|anxious about technology|anxious about new technology','self doubting with technology|cautious about change'),
'extroverted':('extrovert|outgoing|sociable','people focused|people oriented'),
'active':('active|health motivated','action oriented|disciplined'),
'health-conscious':('health conscious|health motivated','disciplined'),
'enthusiastic about AI':('ai enthusiast|tech curious','open to learning'),
'talkative':('talkative','sociable|outgoing'),
'street-smart':('street smart|resourceful','practical|skeptical|sceptical'),
'bad-tempered':('bad tempered|irritable','impatient|demanding'),
'frugal':('frugal|thrifty|budget|cost conscious|price conscious|value conscious|value seeking|value minded','careful'),
'conscientious':('conscientious|responsible|diligent','careful|organized|thorough'),
'caring':('caring|considerate|affectionate|empathetic','concerned parent|involved parent'),
'self-critical':('self critical|self doubting','self reflective|self aware'),
}
interest_patterns=[
('hiking','hiking','outdoor|nature|national parks|camping'),('traveling','travel|road trip|trip planning','sightseeing|coastal|small town'),('photography','photograph|headshot','camera|mobile photography'),('exploring nature','nature|national parks|waterfalls','outdoor|hiking|camping|scenic'),
('painting','painting|oil painter','visual art|art|illustration|printmaking'),('sketching','sketch|drawing','illustration|visual art|painting'),('visiting art museums','art museum','museum|art exhibitions|exhibitions|art|art history'),('exploring historical places','historic site|historic missions','architecture|history|sightseeing'),
('contemporary art','contemporary art','art|visual art|exhibitions|art museum'),('cycling','cycling|bicycl','outdoor'),('second-hand fashion','second hand fashion|thrift fashion','bargain shopping|shopping'),('cooking','cooking|fried rice','food|cuisine'),('learning languages','language|mandarin',''),('weekend trips','weekend trip','travel|outdoor trip'),
('restoring old bicycles','bicycl','repair|mechanical|hands on'),('gardening','gardening',''),('football','football|soccer',''),('local history','local history|manchester history','history|historic'),
('mobile games','mobile gam','gaming|games|video games'),('short videos on Chinese social media','short videos','social media|videos|video watching|watching videos'),('reading','reading|books|novel|fiction|literature|murakami|1q84',''),('Japanese literary fiction','murakami|1q84|japanese literary|literary fiction','fiction|novel|literature|reading'),('K-pop','k pop','concert|fan craft'),
('mystery novels','mystery','novel|fiction|reading|books'),('yoga','yoga','fitness|wellness'),('exploring coffee shops','coffee shop|cafes|coffee culture','coffee|local shops'),('documentaries','documentar','videos'),
('cooking traditional Mexican food','mexican cooking|mexican cuisine','cooking|food'),('watching soccer','soccer|football',''),('playing guitar','guitar','music'),('outdoor activities with family','family outdoor|outdoor activities with family','outdoor|family activities|family time|parks|zoo'),
('gym','gym|strength training','fitness|health'),('padel','padel',''),('networking','networking',''),('emerging technologies','emerging tech|ai tools','tech|technology|gadgets'),('stock and cryptocurrency investing','stock|equities|cryptocurrency|crypto','investing|finance|portfolio|debt funds'),('AI tools','ai tools','technology|tech curious'),('travel','travel|road trip','sightseeing'),('his grandchildren','grandchild|grandkids|grandparent','family'),('baking','baking','cooking'),('podcasts','podcast',''),('local museums','local museum','museum|art exhibitions')]
concepts.update({k:(a,b) for k,a,b in interest_patterns})
def item_score(p,r):
    if norm(p)==norm(r):return 1.
    a,b=concepts.get(r,('',''))
    if a and re.search(a,norm(p)):return 1.
    if b and re.search(b,norm(p)):return .5
    return 0.

def score(k,p,r):
    if r is None:return None,'unscorable','Reference missing.'
    if norm(p)==norm(r):return 1.,'normalized_exact','Same value after case and punctuation normalization.'
    if k=='age':
        delta=abs(p-r);v=max(0.,1-.1*delta)
        return v,'age_tolerance',f'Age error {delta} years.'
    if isinstance(r,list):
        m=np.array([[item_score(a,b) for b in r] for a in p]);i,j=linear_sum_assignment(-m)
        pairs=[(p[a],r[b],float(m[a,b])) for a,b in zip(i,j) if m[a,b]>0]
        v=2*sum(x[2] for x in pairs)/(len(p)+len(r))
        return v,'semantic_set','One-to-one weighted F1 matches '+json.dumps(pairs,ensure_ascii=False)
    a,b=norm(p),norm(r)
    if k in ['location','place_of_birth']:
        city=b.split()[0];country={'seattle':'united states','portland':'united states','boston':'united states','denver':'united states','austin':'united states','vancouver':'canada','madrid':'spain','buenos':'argentina','manchester':'united kingdom','szeged':'hungary','copenhagen':'denmark','alexandria':'egypt','shanghai':'china','fuyang':'china','tokyo':'japan','sydney':'australia','guadalajara':'mexico','dubai':'united arab emirates','phoenix':'united states'}.get(city,'')
        a=a.replace('usa','united states').replace('uae','united arab emirates');a=re.sub(r'\buk\b','united kingdom',a)
        v=1 if city in a.split() and not re.search('outside|unknown',a) else .5 if any(t in a for t in ['washington','oregon','massachusetts','texas','colorado','british columbia','anhui']) and any(t in a and t in b for t in ['washington','oregon','massachusetts','texas','colorado','british columbia','anhui']) else .25 if country and country in a else 0
    elif k=='nationality':v=1 if a==b or (a=='united states' and b=='american') else .25 if a=='european' and b in ['hungarian'] else 0
    elif k=='income_level':
        def ranks(t):
            if 'well off' in t:return [3,4]
            t=t.replace('lower middle','lower-middle').replace('upper middle','upper-middle')
            return [i for i,s in enumerate(['low','lower-middle','middle','upper-middle','high']) if re.search(r'(?<![a-z-])'+s+r'(?![a-z-])',t)]
        ps,rs=ranks(a),ranks(b);v=sum(max(0,1-.5*min(abs(i-j) for j in rs)) for i in ps)/len(ps) if ps and rs else 0
    elif k=='relationship_status':v=1 if (('single' in a and b=='single') or ('married' in a and b=='married') or ('relationship' in a or 'partnered' in a) and 'relationship' in b) else 0
    elif k=='education':
        if 'high school' in b and 'currently' in b:v=1 if any(t in a for t in ['in progress','student','currently','no degree yet']) else .5 if 'high school' in a or 'secondary' in a else 0
        elif b=='high school':v=1 if 'high school' in a or 'secondary school' in a else 0
        elif 'did not finish' in b:v=1 if a=='some college' else 0
        elif 'vocational' in b:v=.5 if 'vocational' in a else .25 if 'high school' in a or 'secondary' in a else 0
        else:
            degree=.5 if 'bachelor' in a else 0
            if 'master' in b:degree=.25 if 'bachelor' in a else .5 if 'master' in a else 0
            field=.3 if any(t in a and t in b for t in ['psychology','art history','marketing','graphic design','accounting','business administration']) else .15 if ('fine arts' in a and 'art history' in b) or ('business' in a and 'business administration' in b) else 0
            uni=.2 if any(t in a and t in b for t in ['washington','british columbia','complutense','boston university','guadalajara']) else 0
            v=degree+field+uni
    elif k=='occupation':
        if 'photographer' in b:v=1 if 'freelance photographer' in a else .75 if 'photographer' in a else 0
        elif 'illustrator' in b:v=1 if 'freelance illustrator' in a else .75 if 'illustrator' in a else .5 if 'painter' in a or 'artist' in a else .25 if 'creative' in a or 'design professional' in a else 0
        elif 'customer success' in b:v=.25 if 'office' in a or 'remote' in a else 0
        elif 'maintenance supervisor' in b:v=.5 if 'bus' in a and ('mechanic' in a or 'maintenance' in a) else .25 if 'bus depot worker' in a else 0
        elif 'real estate' in b:v=1 if 'real estate' in a else 0
        elif 'high school student' in b:v=1 if 'high school' in a else .5 if a=='student' else 0
        elif 'ux researcher' in b:v=1 if a=='ux researcher' else .5 if 'researcher' in a or 'ux designer' in a else 0
        elif 'restaurant manager' in b:v=.75 if 'owner manager' in a else 1 if 'restaurant manager' in a else .25 if a=='manager' else 0
        elif 'manufacturer' in b:v=.5 if 'manufacturing' in a and ('executive' in a or 'operations' in a) else 0
        elif 'retired' in b:v=.5 if 'retired' in a else 0
        else:v=.25 if 'office' in a else 0
    else:v=0
    return float(v),'semantic_scalar',f'Rubric component/granularity match gives {v:g} credit.'
