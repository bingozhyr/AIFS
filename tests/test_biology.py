import json
import numpy as np
import pandas as pd
import pytest
from aifs_experiments.biology import bh, correlation, cohens_d, read_panels, compare_panels
from aifs_experiments.spatial import cached_graph, section_graph, moran_by_gene, eta_squared, balanced_indices, taxonomy_seeds, panel_indices
from aifs_experiments.enrichment import summarize, profile
from aifs_experiments.data import load_neural_fold, verify_data


def test_moran_matches_dense_section_centered_formula():
    x=np.array([[1.,4],[2,3],[4,2],[30,4],[20,3],[10,2]])
    sections=np.array(['a']*3+['b']*3)
    neighbors=np.array([[1,2],[0,2],[1,0],[4,5],[3,5],[4,3]])
    graph=cached_graph(neighbors,sections,k=2)
    z=x.copy()
    for s in np.unique(sections):z[sections==s]-=z[sections==s].mean(0)
    expected=(z*(graph.toarray()@z)).sum(0)/(z*z).sum(0)
    np.testing.assert_allclose(moran_by_gene(x,graph,sections,block_size=1),expected)
    assert np.isnan(moran_by_gene(np.ones((6,1)),graph,sections)).all()
    neighbors[0,0]=3
    with pytest.raises(ValueError,match='cross-section'):cached_graph(neighbors,sections,k=2)


def test_spatial_knn_does_not_cross_sections_or_include_self():
    coordinates=np.array([[0,0],[0,0],[1,0],[0,0],[1,0],[2,0]])
    sections=np.array([0,0,0,1,1,1])
    graph=section_graph(coordinates,sections,k=15)
    np.testing.assert_allclose(graph.sum(1),1)
    assert graph.diagonal().sum()==0 and graph[:3,3:].nnz==0


def test_eta_and_association():
    x=np.array([[0.,2],[0,2],[4,2],[4,2]])
    labels=np.array([0,0,1,1])
    np.testing.assert_allclose(eta_squared(x,labels),[1,0])
    assert correlation(x,labels)[0,0]==1
    assert np.isnan(correlation(x,labels)[1,0])
    assert np.isnan(cohens_d(x,labels,[0,1])).all()
    np.testing.assert_allclose(bh([.01,.04,.03]),[.03,.04,.04])


def test_balancing_is_reproducible_and_keeps_all_sections():
    sections=np.repeat([0,1],12);labels=np.tile(np.repeat([0,1],6),2)
    a=balanced_indices(sections,labels,7,minimum=2,cap=3)
    np.testing.assert_array_equal(a,balanced_indices(sections,labels,7,minimum=2,cap=3))
    assert len(a)==12 and len(set(taxonomy_seeds()))==50
    assert taxonomy_seeds()[0]==20260724
    order=np.random.default_rng(1).permutation(45)
    sections=np.repeat(['c','a','b'],15)[order]
    labels=np.tile(np.repeat([2,0,1],[7,5,3]),3)[order]
    rng=np.random.default_rng(37)
    eligible=[l for l in np.unique(labels) if all(np.sum((labels==l)&(sections==s))>=2 for s in np.unique(sections))]
    reference=[]
    for s in np.unique(sections):
        for l in eligible:
            pool=np.flatnonzero((sections==s)&(labels==l))
            reference.append(np.sort(rng.choice(pool,3,replace=False)) if len(pool)>3 else pool)
    # Include eligible labels across every section, with unequal group sizes.
    np.testing.assert_array_equal(balanced_indices(sections,labels,37,minimum=2,cap=3),np.sort(np.concatenate(reference)))


def test_spatial_panels_do_not_merge_budgets_or_ambiguous_symbols():
    frame=pd.DataFrame([dict(task='neural',method='AIFS',fold=0,target_k=1,gene='a')])
    np.testing.assert_array_equal(panel_indices(frame,np.array(['id1','id2']),np.array(['a','b']))['AIFS',0],[0])
    with pytest.raises(ValueError,match='one-to-one'):
        panel_indices(frame,np.array(['id1','id2']),np.array(['a','a']))
    frame=pd.concat([frame,frame.assign(target_k=2,gene='b')])
    with pytest.raises(ValueError,match='one budget'):
        panel_indices(frame,np.array(['id1','id2']),np.array(['a','b']))


def test_panel_indices_are_not_silently_rounded(tmp_path):
    path=tmp_path/'panels.csv'
    pd.DataFrame([dict(task='neural',method='AIFS',fold=.5,target_k=10,gene='a')]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='nonnegative integers'):read_panels(path)


def test_specificity_includes_fae_and_missing_is_not_negative(tmp_path):
    manifest=[dict(query=m,method=m,fold=0) for m in ['AIFS','FAE','STG']]
    def term(query,native):
        return dict(query=query,source='GO:BP',native=native,name='synapse organization',p_value=.01,significant=True)
    response={'result':[term('AIFS','1'),term('AIFS','2'),term('FAE','1')]}
    counts=summarize(response,manifest,tmp_path,baselines=['FAE','STG'])
    assert len(counts)==3
    specific=pd.read_csv(tmp_path/'specificity_frequency.csv',dtype={'native':str})
    assert specific.native.tolist()==['2']
    with pytest.raises(ValueError,match='Missing baseline'):
        summarize(response,manifest,tmp_path,baselines=['missing'])


def test_enrichment_requires_explicit_network_and_matching_cache(tmp_path):
    with pytest.raises(PermissionError):profile({'q':['a']},['a','b'],tmp_path,organism='hsapiens')
    assert (tmp_path/'request.json').exists()
    with pytest.raises(ValueError,match='different request'):
        profile({'q':['b']},['a','b'],tmp_path,organism='hsapiens')


def test_shared_neural_data_and_checksum(tmp_path):
    shared=tmp_path/'shared';shared.mkdir();fold=tmp_path/'fold_0';fold.mkdir()
    np.save(shared/'x.npy',np.arange(12,dtype=np.float32).reshape(6,2))
    np.save(shared/'x_external.npy',np.ones((3,2),np.float32))
    np.save(shared/'feature_names.npy',np.array(['a','b']))
    np.save(fold/'train.npy',np.array([0,2,4,5]));np.save(fold/'validation.npy',np.array([1,3]))
    (fold/'shared.json').write_text(json.dumps({'directory':'../shared'}))
    x,val,ext,names,fingerprint,hashes=load_neural_fold(fold)
    assert x.shape==(4,2) and val.shape==(2,2) and ext.shape==(3,2) and len(fingerprint)==64
    assert 'shared/x.npy' in hashes
    (tmp_path/'DATA_SHA256.json').write_text(json.dumps({'shared/x.npy':{'bytes':1,'sha256':'bad'}}))
    with pytest.raises(ValueError,match='verification failed'):verify_data(tmp_path)


def test_strict_difference_removes_other_fold_baseline_gene(tmp_path):
    panels=[]
    for f in range(2):
        folder=tmp_path/'prepared/pancreas'/f'fold_{f}';folder.mkdir(parents=True)
        rng=np.random.default_rng(1)
        x=rng.normal(size=(30,4));y=np.tile([0,1],15)
        for key,a in dict(x=x,y=y,train=np.arange(20),test=np.arange(20,30),feature_names=np.array(['a','b','c','d'])).items():
            np.save(folder/f'{key}.npy',a)
        (folder/'metadata.json').write_text(json.dumps({'class_names':['zero','one']}))
        for method,genes in [('aifs_penalty_full',['a','c']),('full_weight_topk_refit',['b'] if f==0 else ['a'])]:
            panels.extend(dict(task='pancreas',method=method,fold=f,target_k=10,gene=g) for g in genes)
    path=tmp_path/'panels.csv';pd.DataFrame(panels).to_csv(path,index=False)
    compare_panels(path,tmp_path/'prepared',tmp_path/'out',draws=20)
    sets=json.loads((tmp_path/'out/enrichment_sets.json').read_text())
    assert sets[0]['genes']==['c'] and sets[0]['background']==['a','b','c','d']
    summary=pd.read_csv(tmp_path/'out/random_controls_summary.csv')
    assert set(summary.nonempty_folds)=={2} and np.isfinite(summary.q).all()
