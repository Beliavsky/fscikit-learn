"""Actual sklearn RandomTreesEmbedding target/forest shared random streams."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, issparse
from sklearn.ensemble import RandomTreesEmbedding
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for profile,setting,weighted,seed,cache,pattern,start in itertools.product(range(4),range(2),range(2),[0,42,2**32-1],range(2),range(2),range(3)):
        yield dict(profile=profile,setting=setting,weighted=weighted,seed=seed,cache=cache,pattern=pattern,start=start)


def stages(c):
    g=np.random.RandomState(813+c['profile']); selected=[1,2,0,1] if c['pattern'] else [1,1,2,1]
    for step,(n,nt) in enumerate(zip([31,27,19,23],[2,5,5,3])):
        p=2 if step==3 else 4; x=g.normal(size=(n,p))
        if c['profile']==1:x[g.uniform(size=x.shape)<.2]=np.nan
        elif c['profile']==2:x[:]=1
        elif c['profile']==3:x[:]=np.nan
        w=g.uniform(.2,2,n) if c['weighted'] else None
        if w is not None:w[:2]=0
        yield dict(x=x,q=x[:7].copy(),w=w,nt=nt,warm=step<3,selected=selected[step],method=(step+c['start'])%4,
                   depth=-1 if c['setting'] else 3,budget=5 if c['setting'] else 0,weight_fraction=.05 if c['setting'] and c['weighted'] else 0.,
                   leaf_fraction=.1 if c['setting'] else None,split_fraction=.2 if c['setting'] else None)


def reference(c):
    primary=np.random.RandomState(c['seed']);secondary=np.random.RandomState(123)
    if c['cache']:primary.normal()
    model=RandomTreesEmbedding(sparse_output=bool(c['pattern']),n_jobs=1); result={}; old=0
    lines=[f"4 {c['seed']} {c['cache']}"]
    for step,s in enumerate(stages(c),1):
        x,q,w=s['x'],s['q'],s['w'];n,p=x.shape;chosen=[7,primary,secondary][s['selected']]
        copy=np.random.RandomState(7)
        if s['selected']:copy.set_state(chosen.get_state())
        target=copy.uniform(size=n)
        model.set_params(n_estimators=s['nt'],max_depth=None if s['depth']==-1 else s['depth'],min_samples_leaf=s['leaf_fraction'] or 1,min_samples_split=s['split_fraction'] or 2,max_leaf_nodes=s['budget'] or None,min_weight_fraction_leaf=s['weight_fraction'],warm_start=s['warm'],random_state=chosen)
        if s['method']==3:model.one_hot_encoder_.set_params(drop='first',handle_unknown='ignore',max_categories=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            encoded=model.fit_transform(x,sample_weight=w) if s['method'] in [0,2] else model.fit(x,sample_weight=w).transform(x)
            query=model.transform(q);path,pointer=model.decision_path(q);cats=model.one_hot_encoder_.categories_
            values=dict(train=encoded.toarray() if issparse(encoded) else encoded,query=query.toarray() if issparse(query) else query,
                        leaves=model.apply(x)+1,query_leaves=model.apply(q)+1,path=path.toarray(),pointer=pointer,
                        samples=np.column_stack(model.estimators_samples_)+1,seeds=[e.random_state for e in model.estimators_],random_target=target,importances=model.feature_importances_,
                        counts=[model.n_features_in_,model._n_features_out,len(model.estimators_),model._n_samples,len(model.estimators_)-(old if s['warm'] else 0),model.n_outputs_],
                        tree_stats=[[e.tree_.node_count,e.get_depth(),e.get_n_leaves(),e.max_features_] for e in model.estimators_],categories=np.concatenate(cats)+1,
                        category_offsets=np.r_[0,np.cumsum([len(v) for v in cats])],names=model.get_feature_names_out())
            old=len(model.estimators_)
            for label,matrix in [('csr_train',csr_matrix(encoded)),('csr_query',csr_matrix(query)),('csr_path',path.tocsr())]:
                values.update({label+'_shape':matrix.shape,label+'_indptr':matrix.indptr+1,label+'_indices':matrix.indices+1,label+'_data':matrix.data})
            for it,e in enumerate(model.estimators_,1):
                t=e.tree_;leaf=t.children_left<0
                fields=dict(feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,missing=t.missing_go_to_left,threshold=np.where(leaf,0,t.threshold),value=t.value[:,0,0],mass=t.weighted_n_node_samples,impurity=t.impurity)
                values.update({f'tree{it}_'+key:v for key,v in fields.items()})
        for j in range(1,4):
            values['tail'+str(j)]=[primary.normal(),primary.uniform(),float(primary.randint(0,2**32,dtype=np.uint32))]
            values['other'+str(j)]=[secondary.normal(),secondary.uniform(),float(secondary.randint(0,2**32,dtype=np.uint32))]
        result.update({f's{step}_'+key:np.asarray(v).ravel(order='F') for key,v in values.items()})
        scalar_seed=7 if not s['selected'] else -1
        lines += [f"{n} {p} {len(q)} {s['nt']} {s['depth']} 1 2 {scalar_seed} {int(s['warm'])} {int(w is not None)} {s['method']} 0 {s['selected']}",
                  f"{s['budget']} {s['weight_fraction']} {int(s['leaf_fraction'] is not None)} {s['leaf_fraction'] or 0} {int(s['split_fraction'] is not None)} {s['split_fraction'] or 0}"]
        lines += [' '.join(format(v,'.17g') for v in row) for row in x]
        if w is not None:lines += [' '.join(format(v,'.17g') for v in w)]
        lines += [' '.join(format(v,'.17g') for v in row) for row in q]
    return result,'\n'.join(lines)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    records=[];groups=rng_values=0;maximum={};ih=hashlib.sha256();oh=hashlib.sha256();digest=sha(a.executable) if a.executable else None
    for index,c in enumerate(fixtures()):
        want,data=reference(c);differences=[];got={}
        if a.executable:
            inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
            run=subprocess.run([str(a.executable),str(inp),str(out),'extended'],capture_output=True,text=True)
            if run.returncode:
                records.append(dict(index=index,config=c,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr));continue
            raw=out.read_bytes();oh.update(raw)
            got={k:np.asarray(v,dtype=str if k.endswith('_names') else float) for k,*v in map(str.split,raw.decode().splitlines())}
            if got.keys()!=want.keys():differences.append('fields')
            for key in got.keys()&want.keys():
                v=got[key];expected=want[key];field=key.split('_',1)[1];groups+=1
                rng=field.startswith(('tail','other'))
                if rng:rng_values+=v.size
                exact=not field.endswith(('impurity','importances'))
                if key.endswith('_names'):equal=np.array_equal(v,expected)
                else:
                    equal=v.shape==expected.shape and np.allclose(v,expected,rtol=0 if exact else 2e-10,atol=0 if exact else 2e-12,equal_nan=True)
                    if v.shape==expected.shape:
                        finite=np.isfinite(v)&np.isfinite(expected);maximum[field]=max(maximum.get(field,0),float(np.max(abs(v[finite]-expected[finite]),initial=0)))
                if not equal:differences.append(key)
        record=dict(index=index,config=c,differences=sorted(differences))
        if differences:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in differences if k in want and k in got}
        records.append(record)
        if index%48==0:print(index+1,'embedding stream workflows checked',flush=True)
    assert len(records)==576
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,workflows=len(records),fits=4*len(records),groups=groups,rng_values=rng_values,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'ensemble/_forest.py',root/'ensemble/_base.py',root/'tree/_classes.py',root/'preprocessing/_encoders.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
