"""Bisecting callbacks, separating sklearn 1.6.1's binary-shape defect."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import BisectingKMeans
from compare_kmeans_callback import initializer,suffix
from compare_bisecting_kmeans import tree_arrays
FIELDS=['metadata','centers','labels','inertia','trace','predict','transform','score','fit_predict','fit_transform',
        'tree_centers','children','tree_labels','tree_counts','tree_scores','state_normal','state_raw']
EXACT={'metadata','labels','predict','fit_predict','children','tree_labels','tree_counts','state_normal','state_raw'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

class BinaryShapeBisectingKMeans(BisectingKMeans):
    """Reference witness: correct only the inherited final-count shape check."""
    def _validate_center_shape(self,x,centers):
        if centers.shape!=(2,x.shape[1]):raise ValueError('bisection requires two centers with matching features')

def fixtures():
    for values in itertools.product(range(3),range(4),range(2),range(2),[1,3],[7,4294967295],range(2),[1,2,5]):
        yield dict(zip(['kind','layout','algorithm','strategy','runs','seed','prime','k'],values),limit=8)

def arrays(c):
    r=np.random.RandomState((991+c['seed'])%2**32);x=r.normal(size=(31,3))+np.arange(31)[:,None]%3*3
    x[np.abs(x)<.35]=0;w=np.linspace(.2,2,31) if c['prime'] else np.ones(31)
    if c['prime']:w[::7]=0
    return x,r.normal(size=(5,3))+.5,w,np.linspace(.5,1.5,5)

def request(c):
    return ' '.join(str(c[k]) for k in ['kind','layout','algorithm','strategy','runs','limit','k','seed','prime'])+'\n'+''.join(
        ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in arrays(c))

def callback(kind,trace):
    initialize=initializer(kind,trace)
    def run(x,n_clusters,random_state):
        assert n_clusters==2
        centers=initialize(x,n_clusters,random_state);trace[-1]=np.r_[x.shape[0],trace[-1]]
        return centers
    return run

def source(c):
    x,q,w,qw=arrays(c);r=np.random.RandomState(c['seed'])
    if c['prime']:r.normal()
    trace=[];init=callback(c['kind'],trace)
    options=dict(n_clusters=c['k'],n_init=c['runs'],max_iter=c['limit'],init=init,random_state=r,
        algorithm=['lloyd','elkan'][c['algorithm']],bisecting_strategy=['biggest_inertia','largest_cluster'][c['strategy']])
    corrected=c['k']>2;model=(BinaryShapeBisectingKMeans if corrected else BisectingKMeans)(**options)
    result=[];rejections=[]
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        for stage in range(1,5):
            trace.clear();data=x*(1+.1*(stage-1));ep=[];et=[]
            sparse=c['layout']==1 or c['layout']==2 and stage%2==0 or c['layout']==3 and stage%2==1
            if sparse:data=csr_matrix(data)
            if corrected:
                probe=np.random.RandomState();probe.set_state(r.get_state());raw_trace=[]
                raw=BisectingKMeans(**dict(options,random_state=probe,init=callback(c['kind'],raw_trace)))
                try:raw.fit(data.copy(),sample_weight=w)
                except ValueError as error:
                    assert 'shape' in str(error) and 'number of clusters' in str(error)
                    assert len(raw_trace)==1
                    rejections.append(dict(stage=stage,exception=type(error).__name__,returned_shape=[2,3],required_final_count=c['k'],
                        callback_calls=1,first_trace=raw_trace[0].tolist(),state_normal=suffix(probe)[0].tolist()))
                else:raise AssertionError('unmodified Source shape defect was not reproduced')
            if stage==2:ep=model.fit_predict(data,sample_weight=w).tolist()
            elif stage==3:et=model.fit_transform(data,sample_weight=w).ravel(order='F').tolist()
            else:model.fit(data,sample_weight=w)
            if corrected:
                np.testing.assert_array_equal(trace[0],rejections[-1]['first_trace'])
            query=csr_matrix(q) if stage%2==0 else q
            row=dict(metadata=[model.n_features_in_,2*c['k']-1,len(trace)],centers=model.cluster_centers_.ravel(order='F').tolist(),
                labels=model.labels_.tolist(),inertia=[model.inertia_],trace=np.array(trace).ravel(order='F').tolist(),
                predict=model.predict(query).tolist(),transform=model.transform(query).ravel(order='F').tolist(),
                score=[model.score(query,sample_weight=qw)],fit_predict=ep,fit_transform=et)
            trees=tree_arrays(model,sparse_fit=bool(sparse))
            for key in ['tree_centers','children','tree_labels','tree_counts','tree_scores']:
                row[key]=np.asarray(trees[key]).ravel(order='F').tolist()
            row['state_normal'],row['state_raw']=[a.tolist() for a in suffix(r)];result.append(row)
    return result,rejections,len(notes)

def source_guards():
    records=[]
    for sparse,bad in itertools.product([False,True],['shape','width','nonfinite']):
        def invalid(x,n_clusters,random_state):
            x=x.toarray() if hasattr(x,'toarray') else x;centers=x[:n_clusters].copy()
            if bad=='shape':return centers[:-1]
            if bad=='width':return centers[:,:-1]
            centers[0,0]=np.nan;return centers
        x=np.arange(60,dtype=float).reshape(20,3)
        try:BisectingKMeans(n_clusters=2,n_init=1,init=invalid,random_state=7).fit(csr_matrix(x) if sparse else x)
        except ValueError:records.append(dict(sparse=sparse,invalid=bad,rejected=True))
        else:raise AssertionError('Source accepted malformed initializer')
    return records

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
    args=ap.parse_args();assert sklearn.__version__=='1.6.1'
    guards=source_guards();cases=list(fixtures());requests=[request(c) for c in cases];expected=[];rejects=[];warns=0
    for i,c in enumerate(cases):
        value,rejections,count=source(c);expected.append(value);rejects.append(rejections);warns+=count
        if (i+1)%200==0:print('Source bisecting callback',i+1,flush=True)
    records=[];output_hash=hashlib.sha256();state_checks=0
    for start in range(0,len(cases),8):
        with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as output:
            proc=subprocess.run([args.executable],input=''.join(requests[start:start+8]),text=True,stdout=output,stderr=subprocess.PIPE)
            output.seek(0);text=output.read()
        assert proc.returncode==0,(start,proc.stderr,text[-1500:]);output_hash.update(text.encode());rows=iter(text.splitlines())
        for i in range(start,min(start+8,len(cases))):
            actual=[];diff=[]
            for stage,want in enumerate(expected[i],1):
                row={k:np.fromstring(next(rows),sep=' ').tolist() for k in FIELDS};actual.append(row)
                for key in FIELDS:
                    a,b=row[key],want[key];state_checks+=key.startswith('state_')
                    equal=a==b if key in EXACT else len(a)==len(b) and np.allclose(a,b,atol=3e-8,rtol=3e-8)
                    if not equal:diff.append(dict(stage=stage,field=key))
            records.append(dict(case=cases[i],native=actual,reference=expected[i],differences=diff,
                reference_kind='binary_shape_correction' if rejects[i] else 'unmodified_sklearn',unmodified_source_rejections=rejects[i]))
        assert next(rows,None) is None
    failures=[i for i,r in enumerate(records) if r['differences']]
    deviations=[i for i,r in enumerate(records) if r['unmodified_source_rejections']]
    report=dict(cases=len(cases),fits=4*len(cases),state_checks=state_checks,failures=failures,records=records,source_guards=guards,
        unmodified_source_outcome_mismatches=deviations,unmodified_source_rejections=sum(map(len,rejects)),
        callback_calls=sum(row['metadata'][2] for case in expected for row in case),source_warnings=warns,
        input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),
        executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('Bisecting callback:',len(cases),'cases;',len(failures),'reference-field failures;',len(deviations),'explicit Source-defect outcome differences',flush=True)
    return bool(failures)

if __name__=='__main__':raise SystemExit(main())
