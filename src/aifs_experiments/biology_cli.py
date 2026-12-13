"""Post-selection biological analyses of completed model outputs."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('export-panels')
    p.add_argument('--results',required=True);p.add_argument('--output',required=True)
    p.add_argument('--target-k',type=int,default=10)
    p=commands.add_parser('panels')
    for name in ['panels','data-root','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--reference',default='full_weight_topk_refit')
    p.add_argument('--methods',nargs='+',default=['aifs_penalty_full'])
    p.add_argument('--target-k',type=int,default=10);p.add_argument('--draws',type=int,default=20000)
    p=commands.add_parser('enrich')
    p.add_argument('--request',required=True);p.add_argument('--output',required=True)
    p.add_argument('--allow-network',action='store_true')
    p=commands.add_parser('enrich-glm')
    p.add_argument('--sets',required=True);p.add_argument('--output',required=True)
    p.add_argument('--allow-network',action='store_true')
    p.add_argument('--cached-responses')
    p=commands.add_parser('enrich-summary')
    for name in ['response','manifest','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--reference',default='AIFS')
    p.add_argument('--baselines',nargs='+',default=['FAE','STG','ReconST','LassoNet','HVG'])
    p=commands.add_parser('spatial')
    for name in ['data','panels','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--k',type=int,default=15);p.add_argument('--seeds',type=int,default=50)
    p.add_argument('--minimum',type=int,default=20);p.add_argument('--cap',type=int,default=100)
    p=commands.add_parser('plot')
    p.add_argument('--table',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('umap')
    for name in ['data','panels','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--fold',type=int,default=0);p.add_argument('--seed',type=int,default=20260724)
    p=commands.add_parser('expression')
    p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--genes',nargs='+',required=True);p.add_argument('--section')
    p=commands.add_parser('verify-data');p.add_argument('--root',required=True)
    args=vars(parser.parse_args(argv));command=args.pop('command')
    if command=='export-panels':
        from .biology import export_panels
        export_panels(**args)
    elif command=='panels':
        from .biology import compare_panels
        compare_panels(**args)
    elif command=='enrich':
        from .enrichment import profile
        request=json.loads(Path(args.pop('request')).read_text())
        profile(request['query'],request['background'],organism=request['organism'],
            sources=request.get('sources'),**args)
    elif command=='enrich-glm':
        from .enrichment import profile
        items=json.loads(Path(args['sets']).read_text());out=Path(args['output'])
        statuses=[];terms=[]
        for i,item in enumerate(items):
            name=f'query_{i:03d}'
            if len(item['genes'])<2:
                statuses.append(dict(query=name,task=item['task'],status='fewer_than_two_genes'))
                continue
            if args['cached_responses']:
                cache=Path(args['cached_responses'])/item['task']
                request=json.loads((cache/'request.json').read_text())
                if set(request['query'])!=set(item['genes']) or set(request['background'])!=set(item['background']):
                    raise ValueError('Frozen functional-enrichment query does not match the supplied gene set')
                response=json.loads((cache/'response.json').read_text())
            else:
                response=profile({name:item['genes']},item['background'],out/name,organism='hsapiens',
                    sources=['GO:BP','GO:MF','GO:CC','REAC'],allow_network=args['allow_network'])
            statuses.append(dict(query=name,task=item['task'],method=item['method'],status='complete',
                significant_terms=sum(bool(r.get('significant')) for r in response['result'])))
            terms.extend(dict(task=item['task'],method=item['method'],**r) for r in response['result'])
        out.mkdir(parents=True,exist_ok=True)
        (out/'status.json').write_text(json.dumps(statuses,indent=2)+'\n')
        pd.DataFrame(terms).to_csv(out/'terms.csv',index=False)
    elif command=='enrich-summary':
        from .enrichment import summarize
        response=json.loads(Path(args.pop('response')).read_text())
        manifest=json.loads(Path(args.pop('manifest')).read_text())
        summarize(response,manifest,**args)
    elif command=='verify-data':
        from .data import verify_data
        print(json.dumps(verify_data(**args),indent=2))
    else:
        from . import spatial
        function={'spatial':spatial.analyze,'plot':spatial.plot_metrics,
                  'umap':spatial.plot_umap,'expression':spatial.plot_expression}[command]
        function(**args)


if __name__=='__main__':
    main()
