"""Version-recorded g:Profiler queries and paired-fold term specificity."""
import hashlib
import json
from pathlib import Path
import re
import time
import pandas as pd
import requests

URL = 'https://biit.cs.ut.ee/gprofiler/api/gost/profile/'
NEURAL_PATTERN = r'synap|neuron|axon|dendrit|glutamat|gaba|neurotrans|membrane potential|ion channel|brain|nervous system'


def profile(query, background, output, *, organism, sources=None, allow_network=False):
    background = sorted(set(background))
    query = {str(k): sorted(set(v)) for k,v in query.items()}
    if not background or not query or any(not v or not set(v)<=set(background) for v in query.values()):
        raise ValueError('Nonempty queries must be subsets of the custom candidate background')
    payload = dict(organism=organism, query=query, background=background, domain_scope='custom',
        sources=sources or ['GO:BP','REAC','KEGG','WP'], significance_threshold_method='fdr',
        user_threshold=.05, ordered=False, all_results=False, no_evidences=False)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    request_file, response_file = output/'request.json', output/'response.json'
    if request_file.exists() and json.loads(request_file.read_text()) != payload:
        raise ValueError('Existing query cache has a different request; use a new directory')
    request_file.write_text(json.dumps(payload, indent=2)+'\n')
    if response_file.exists():
        response = json.loads(response_file.read_text())
    else:
        if not allow_network:
            raise PermissionError('Query saved; --allow-network authorizes gene-list submission')
        for attempt in range(3):
            try:
                result = requests.post(URL, json=payload, timeout=(20,240))
                result.raise_for_status()
                response = result.json()
                if not isinstance(response.get('result'), list) or not response.get('meta',{}).get('version'):
                    raise ValueError('Malformed g:Profiler response')
                response_file.write_text(json.dumps(response, indent=2)+'\n')
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(5*(attempt+1))
    if set(response['meta']['query_metadata']['queries']) != set(query):
        raise ValueError('Cached response does not match the requested query identities')
    (output/'receipt.json').write_text(json.dumps(dict(url=URL, version=response['meta']['version'],
        response_sha256=hashlib.sha256(response_file.read_bytes()).hexdigest()), indent=2)+'\n')
    return response


def summarize(response, manifest, output, *, reference='AIFS', baselines=None):
    """Summarize query/method/fold rows, requiring matched baseline folds."""
    manifest = pd.DataFrame(manifest)
    if manifest.empty or manifest['query'].duplicated().any():
        raise ValueError('A nonempty, unique query manifest is required')
    lookup = manifest.set_index('query').to_dict('index')
    if manifest.duplicated(['method','fold']).any():
        raise ValueError('Each method/fold requires one query')
    sets = {(r['method'], int(r['fold'])): {} for r in lookup.values()}
    terms = []
    for term in response['result']:
        if not term.get('significant') or float(term['p_value']) > .05:
            continue
        r = lookup[term['query']]
        row = dict(method=r['method'], fold=int(r['fold']), source=term['source'],
            native=term['native'], name=term['name'], adjusted_p=float(term['p_value']),
            neural_keyword=bool(re.search(NEURAL_PATTERN,term['name'],re.I)))
        sets[r['method'],int(r['fold'])][term['source'],term['native']] = row
        terms.append(row)
    counts = [dict(method=m, fold=f, significant_terms=len(v),
        neural_terms=sum(t['neural_keyword'] for t in v.values())) for (m,f),v in sets.items()]
    baselines = list(baselines or ['FAE','STG','ReconST','LassoNet','HVG'])
    folds = sorted(f for m,f in sets if m == reference)
    if not folds:
        raise ValueError('Reference panels are missing')
    for method in baselines:
        if any((method, f) not in sets for f in folds):
            raise ValueError(f'Missing baseline queries: {method}')
    specific = []
    for f in folds:
        other = set().union(*(sets[m,f] for m in baselines))
        specific.extend(dict(**row, specific=True) for key,row in sets[reference,f].items() if key not in other)
    out = Path(output); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(terms).to_csv(out/'significant_terms.csv',index=False)
    count_frame = pd.DataFrame(counts)
    count_frame.to_csv(out/'counts_by_fold.csv',index=False)
    count_frame.groupby('method')[['significant_terms','neural_terms']].agg(['mean','std']).to_csv(out/'summary.csv')
    detail = pd.DataFrame(specific, columns=['method','fold','source','native','name','adjusted_p','neural_keyword','specific'])
    detail.to_csv(out/'specificity_by_fold.csv',index=False)
    detail.groupby(['source','native','name']).fold.nunique().rename('specific_folds').to_csv(out/'specificity_frequency.csv')
    return counts
