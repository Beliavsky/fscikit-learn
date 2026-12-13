"""Raw randomized spectral co-/biclustering stages against sklearn 1.6.1."""
from pathlib import Path
import argparse,itertools,json,os,subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import sklearn
from sklearn.cluster import SpectralCoclustering,SpectralBiclustering
from sklearn.utils.extmath import randomized_svd
from sklearn.cluster._bicluster import _scale_normalize
from compare_bicluster import Trace,canonical,normalize_info

class RandomTrace(Trace):
    def _svd(self,array,n_components,n_discard):
        left,right=super()._svd(array,n_components,n_discard)
        extra=10 if self.n_svd_vecs is None else self.n_svd_vecs
        _,self.spectrum,_=randomized_svd(array,n_components,n_oversamples=extra,random_state=self.random_state)
        return left,right

class SourceCo(RandomTrace,SpectralCoclustering):pass
class SourceBi(RandomTrace,SpectralBiclustering):pass

def fixtures():
    for shape,seed,extra,mini,init in itertools.product([(31,23),(23,31),(60,42)],[0,7],[-1,0,2,10],[False,True],['k-means++','random']):
        for clusters in [2,3]:
            yield dict(n=shape[0],p=shape[1],seed=seed,extra=extra,mini=mini,init=init,kind=0,kr=clusters,kc=clusters,method='scale',components=3,best=2)
        for method in ['scale','bistochastic','log']:
            yield dict(n=shape[0],p=shape[1],seed=seed,extra=extra,mini=mini,init=init,kind=1,kr=3,kc=2,method=method,components=3,best=2)

def run(executable,destination):
    assert sklearn.__version__=='1.6.1'
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='running',configurations=0,groups=0,maximum_absolute_error=0.,failures=[])
    def save():destination.write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures()):
        n,p,kr,kc=c['n'],c['p'],c['kr'],c['kc'];rng=np.random.RandomState(917+n+p)
        rows=rng.permutation(np.arange(n)%3);cols=rng.permutation(np.arange(p)%3)
        levels=rng.uniform(2,8,(3,3))+15*np.eye(3)
        x=levels[rows[:,None],cols]+rng.uniform(.1,.8,(n,p))
        kwargs=dict(n_init=3,random_state=c['seed'],mini_batch=c['mini'],init=c['init'],svd_method='randomized',n_svd_vecs=None if c['extra']==-1 else c['extra'])
        model=SourceCo(n_clusters=kr,**kwargs) if c['kind']==0 else SourceBi(n_clusters=(kr,kc),method=c['method'],n_components=c['components'],n_best=c['best'],**kwargs)
        model.fit(x)
        prefix=destination.parent/(destination.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
        header=[c['kind'],n,p,kr,kc,c['components'],c['best'],3,c['seed'],c['mini'],c['extra']]
        payload=' '.join(map(str,header))+'\n'+c['method']+' '+c['init']+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
        inp.write_text(payload);proc=subprocess.run([str(executable),str(inp),str(out)],capture_output=True,text=True)
        prefix.with_suffix('.stderr').write_text(proc.stdout+proc.stderr)
        assert proc.returncode==0,(number,c,proc.stdout,proc.stderr)
        actual={}
        for line in out.read_text().splitlines():
            name,*values=line.split();actual[name]=np.array(values,dtype=float)
        blocks=kr if c['kind']==0 else kr*kc
        expected=dict(row_labels=model.row_labels_,column_labels=model.column_labels_,rows=model.rows_,columns=model.columns_,
            copied_rows=model.biclusters_[0],copied_columns=model.biclusters_[1],normalized=model.normalized,
            left=model.left,right=model.right,singular=model.spectrum,normalization=normalize_info(x,c['method']),meta=[n,p,blocks])
        if c['kind']==0:
            _,rs,cs=_scale_normalize(x)
            expected.update(row_scale=rs,column_scale=cs,embedding=np.vstack([model.left*rs[:,None],model.right*cs[:,None]]),cost=[model.last_cost])
        else:
            li,ri=model.chosen
            expected.update(left_errors=model.piece_errors[0],right_errors=model.piece_errors[1],best_left=li,best_right=ri,row_projection=x@model.right[:,ri],column_projection=x.T@model.left[:,li])
        for i in range(blocks):
            ri,ci=model.get_indices(i)
            expected.update({f'block{i}_rows':ri+1,f'block{i}_columns':ci+1,f'block{i}_shape':model.get_shape(i),f'block{i}_data':model.get_submatrix(i,x)})
        assert actual.keys()==expected.keys(),(number,actual.keys()^expected.keys())
        actual=canonical(actual,c['kind'],kr,kc,n,p);expected=canonical(expected,c['kind'],kr,kc,n,p)
        prefix.with_suffix('.expected.json').write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}))
        differences=[];maximum=0.
        for name,want in expected.items():
            got=actual[name].ravel(order='F');want=np.asarray(want).ravel(order='F')
            discrete=name in ['row_labels','column_labels','rows','columns','copied_rows','copied_columns','meta','normalization','best_left','best_right'] or name.endswith(('_rows','_columns','_shape'))
            tol=0 if discrete else 3.e-8
            if got.shape!=want.shape or not np.allclose(got,want,rtol=tol,atol=tol):differences.append(name)
            if got.shape==want.shape:maximum=max(maximum,float(np.max(abs(got-want),initial=0.)))
            report['groups']+=1
        if differences:report['failures'].append(dict(case=number,config=c,fields=differences,maximum_absolute_error=maximum))
        report['maximum_absolute_error']=max(report['maximum_absolute_error'],maximum);report['configurations']+=1;save()
    report['status']='passed' if not report['failures'] else 'failed';save()
    assert not report['failures'],report['failures'][:3]
    print(json.dumps({k:v for k,v in report.items() if k!='failures'}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();run(a.executable,a.report)
