"""RandomTreesEmbedding raw CSR/CSC input layouts and mixed-format warm fits."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, csc_matrix, issparse
from sklearn.ensemble import RandomTreesEmbedding
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for profile,schedule,setting,weighted,seed,cache,pattern in itertools.product(range(7),range(5),range(2),range(2),[0,2**32-1],range(2),range(2)):
        yield dict(profile=profile,schedule=schedule,setting=setting,weighted=weighted,seed=seed,cache=cache,pattern=pattern,start=schedule%3)


def stages(c):
    g=np.random.RandomState(813); selected=[1,2,0,1] if c['pattern'] else [1,1,2,1]
    layouts=[[1,2,0,2],[2,1,2,0],[1,1,1,1],[2,2,2,2],[0,0,0,0]][c['schedule']]
    for step,(n,nt) in enumerate(zip([31,27,19,23],[2,5,5,3])):
        p=2 if step==3 else 4;x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.65]=0
        if c['profile']==5:x[:3]=0;x[:,-1]=0
        w=g.uniform(.2,2,n) if c['weighted'] else None
        if w is not None:w[:2]=0
        yield dict(x=x,q=x[:7].copy(),w=w,nt=nt,warm=step<3,selected=selected[step],method=(step+c['start'])%4,
                   depth=-1 if c['setting'] else 3,budget=5 if c['setting'] else 0,weight_fraction=.05 if c['setting'] and c['weighted'] else 0.,
                   leaf_fraction=.1 if c['setting'] else None,split_fraction=.2 if c['setting'] else None,storage=layouts[step],query_storage=(step+c['schedule'])%3)


def matrix_input(x,storage,profile):
    if storage==0:return x,{},[' '.join(format(v,'.17g') for v in row) for row in x]
    outer=x if storage==1 else x.T;indices=[];data=[];pointer=[0]
    for row in outer:
        order=list(range(len(row)))
        if profile in [1,2,3,6]:order.reverse()
        for col in order:
            v=row[col]
            if v==0 and profile!=1:continue
            pieces=[v]
            if profile==2:pieces=[v*.25,v*.25,v*.5]
            elif profile==3:pieces=[v,2.**24,-2.**24]
            elif profile==6:pieces=[v/20]*20
            indices.extend([col]*len(pieces));data.extend(pieces)
        pointer.append(len(data))
    if profile==4:
        indices.extend([0]*3);data.extend([np.nan,np.inf,-np.inf])
    ptr=np.asarray(pointer,dtype=np.int32);idx=np.asarray(indices,dtype=np.int32);values=np.asarray(data,dtype=float)
    ctor=csr_matrix if storage==1 else csc_matrix
    # Assign full buffers after construction to preserve inactive capacity.
    result=ctor((values.copy(),idx.copy(),ptr.copy()),shape=x.shape)
    result.indices=idx.copy();result.data=values.copy()
    fields=dict(shape=x.shape,indptr=ptr+1,indices=idx+1,data=values)
    lines=[str(len(values)),' '.join(map(str,ptr+1)),' '.join(map(str,idx+1)),' '.join(format(v,'.17g') for v in values)]
    return result,fields,lines


def reference(c):
    primary=np.random.RandomState(c['seed']);secondary=np.random.RandomState(123)
    if c['cache']:primary.normal()
    model=RandomTreesEmbedding(sparse_output=bool(c['pattern']),n_jobs=1); result={}; old=0
    lines=[f"4 {c['seed']} {c['cache']}"];prepared=[]
    for s in stages(c):
        x,q,w=s['x'],s['q'],s['w'];n,p=x.shape
        design,raw,train_lines=matrix_input(x,s['storage'],c['profile'])
        queries,query_raw,query_lines=matrix_input(q,s['query_storage'],c['profile'])
        prepared.append((s,design,queries,raw,query_raw))
        scalar_seed=7 if not s['selected'] else -1
        lines += [f"{n} {p} {len(q)} {s['nt']} {s['depth']} 1 2 {scalar_seed} {int(s['warm'])} {int(w is not None)} {s['method']} 0 {s['selected']} {s['storage']} {s['query_storage']}",
                  f"{s['budget']} {s['weight_fraction']} {int(s['leaf_fraction'] is not None)} {s['leaf_fraction'] or 0} {int(s['split_fraction'] is not None)} {s['split_fraction'] or 0}"]
        lines += train_lines
        if w is not None:lines += [' '.join(format(v,'.17g') for v in w)]
        lines += query_lines
    for step,(s,design,queries,raw,query_raw) in enumerate(prepared,1):
        x,q,w=s['x'],s['q'],s['w'];n,p=x.shape;chosen=[7,primary,secondary][s['selected']]
        copy=np.random.RandomState(7)
        if s['selected']:copy.set_state(chosen.get_state())
        target=copy.uniform(size=n)
        model.set_params(n_estimators=s['nt'],max_depth=None if s['depth']==-1 else s['depth'],min_samples_leaf=s['leaf_fraction'] or 1,min_samples_split=s['split_fraction'] or 2,max_leaf_nodes=s['budget'] or None,min_weight_fraction_leaf=s['weight_fraction'],warm_start=s['warm'],random_state=chosen)
        if s['method']==3:model.one_hot_encoder_.set_params(drop='first',handle_unknown='ignore',max_categories=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            encoded=model.fit_transform(design,sample_weight=w) if s['method'] in [0,2] else model.fit(design,sample_weight=w).transform(design)
            try:query=model.transform(queries)
            except ValueError as e:
                assert 'Found unknown categories' in str(e),(c,step,str(e))
                return result,'\n'.join(lines)+'\n',dict(stage=step,operation='transform',message=str(e))
            path,pointer=model.decision_path(queries);cats=model.one_hot_encoder_.categories_
            values=dict(train=encoded.toarray() if issparse(encoded) else encoded,query=query.toarray() if issparse(query) else query,
                        leaves=model.apply(design)+1,query_leaves=model.apply(queries)+1,path=path.toarray(),pointer=pointer,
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
        values.update({'input_'+key:v for key,v in raw.items()})
        values.update({'input_query_'+key:v for key,v in query_raw.items()})
        for j in range(1,4):
            values['tail'+str(j)]=[primary.normal(),primary.uniform(),float(primary.randint(0,2**32,dtype=np.uint32))]
            values['other'+str(j)]=[secondary.normal(),secondary.uniform(),float(secondary.randint(0,2**32,dtype=np.uint32))]
        result.update({f's{step}_'+key:np.asarray(v).ravel(order='F') for key,v in values.items()})
    return result,'\n'.join(lines)+'\n',None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    records=[];groups=rng_values=0;maximum={};ih=hashlib.sha256();oh=hashlib.sha256();digest=sha(a.executable) if a.executable else None
    for index,c in enumerate(fixtures()):
        want,data,source_rejection=reference(c);differences=[];got={}
        if a.executable:
            inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
            run=subprocess.run([str(a.executable),str(inp),str(out),'extended'],capture_output=True,text=True)
            if source_rejection:
                if run.returncode==0 or 'unknown' not in (run.stdout+run.stderr).lower() or 'categor' not in (run.stdout+run.stderr).lower():differences.append('rejection')
            elif run.returncode:
                records.append(dict(index=index,config=c,source_rejection=None,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr));continue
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
        record=dict(index=index,config=c,source_rejection=source_rejection,differences=sorted(differences))
        if differences:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in differences if k in want and k in got}
        records.append(record)
        if index%48==0:print(index+1,'embedding storage workflows checked',flush=True)
    assert len(records)==1120
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,workflows=len(records),planned_fits=4*len(records),fits=sum(4 if not r['source_rejection'] else r['source_rejection']['stage'] for r in records),source_rejections=sum(r['source_rejection'] is not None for r in records),completed_workflows=sum(r['source_rejection'] is None for r in records),groups=groups,rng_values=rng_values,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'ensemble/_forest.py',root/'ensemble/_base.py',root/'tree/_classes.py',root/'preprocessing/_encoders.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
