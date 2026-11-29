"""TF-IDF dense/raw CSR document-frequency, signed logs, IEEE and refit state."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix,issparse
import sklearn
from sklearn.feature_extraction.text import TfidfTransformer

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def matrices(kind):
    rng=np.random.RandomState(41);x=rng.poisson(2,size=(5,4)).astype(float);x[:,-1]=0
    q=rng.poisson(2,size=(3,4)).astype(float)
    if kind in ['raw','signed','zero','huge','tiny']:
        data=np.array([0.,2.,1.,1.,3.,2.,1.,4.])
        if kind=='signed':data[1]=-2;data[5]=-1
        if kind=='zero':data[:]=0
        if kind=='huge':data[:]=1.e308
        if kind=='tiny':data[:]=1.e-300
        x=csr_matrix((data,[3,0,1,1,0,3,2,2],[0,4,6,8]),shape=(3,4))
        q=csr_matrix((data[::-1].copy(),[1,3,0,0,2,3,1,1],[0,3,8]),shape=(2,4))
    return x,q

def fixtures():
    for kind,idf,smooth,sublinear,norm in itertools.product(
            ['dense','raw','signed','zero','huge','tiny'],[False,True],[False,True],[False,True],[None,'l1','l2']):
        yield dict(kind=kind,idf=idf,smooth=smooth,sublinear=sublinear,norm=norm,mode=0),*matrices(kind)
    for kind,norm,smooth in itertools.product(['dense','raw'],[None,'l1','l2'],[False,True]):
        yield dict(kind=kind,idf=True,smooth=smooth,sublinear=False,norm=norm,mode=1),*matrices(kind)
    for idf,norm in itertools.product([False,True],[None,'l1','l2']):
        yield dict(kind='raw',idf=idf,smooth=True,sublinear=False,norm=norm,mode=2),*matrices('raw')

def payload(c,x,q):
    lines=[' '.join(map(str,[x.shape[0],x.shape[1],q.shape[0],int(issparse(x)),int(c['idf']),int(c['smooth']),
        int(c['sublinear']),[None,'l1','l2'].index(c['norm']),c['mode']]))]
    for a in [x,q]:
        if issparse(a):lines += [str(a.nnz),' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),
            ' '.join(format(v,'.17g') for v in a.data)]
        else:lines.append(' '.join(format(v,'.17g') for v in a.ravel(order='F')))
    if c['mode']==2:lines.append('1 2 3 4')
    return '\n'.join(lines)+'\n'

def parse(output,c):
    lines=iter(output.splitlines());out={}
    for key in ['fit','query']+(['refit'] if c['mode']==1 else []):
        header=next(lines).split();assert header[0]==key
        if header[1]=='S':
            n,p,nnz=map(int,header[2:]);ptr=np.fromstring(next(lines),sep=' ',dtype=int)
            indices=np.fromstring(next(lines),sep=' ',dtype=int);data=np.fromstring(next(lines),sep=' ')
            assert len(indices)==len(data)==nnz;out[key]=csr_matrix((data,indices,ptr),shape=(n,p))
        else:
            n,p=map(int,header[2:]);out[key]=np.fromstring(next(lines),sep=' ').reshape(n,p,order='F')
    name,count=next(lines).split();assert name=='idf';out['idf']=np.fromstring(next(lines),sep=' ');assert len(out['idf'])==int(count)
    assert next(lines,None) is None;return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];rejections=[];source_warnings=[];error=0.;values=0
    for index,(c,x,q) in enumerate(fixtures()):
        source=TfidfTransformer(use_idf=c['idf'],smooth_idf=c['smooth'],sublinear_tf=c['sublinear'],norm=c['norm'])
        source_error=None;wanted={}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if c['mode']==2:source.idf_=np.arange(1.,5.);wanted['fit']=source.transform(x)
                else:wanted['fit']=source.fit_transform(x)
                wanted['query']=source.transform(q)
                if c['mode']==1:source.use_idf=False;source.fit(x);wanted['refit']=source.transform(q)
                wanted['idf']=source.idf_ if hasattr(source,'idf_') else np.empty(0)
            except ValueError as e:source_error=str(e)
        if caught:source_warnings.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload(c,x,q),capture_output=True,text=True)
        if source_error:
            assert run.returncode!=0 and 'TF-IDF normalization requires finite weighted data' in run.stdout+run.stderr,(index,c,source_error,run.stdout,run.stderr)
            rejections.append(dict(fixture=index,error=source_error,passed=True));checks.append(dict(fixture=index,field='source_rejection',passed=True))
        else:
            assert run.returncode==0,(index,c,run.stdout,run.stderr);actual=parse(run.stdout,c)
            for key,want in wanted.items():
                got=actual[key]
                if key!='idf' and not issparse(x):want=want.toarray()
                assert got.shape==want.shape
                fields=[('indptr',got.indptr,want.indptr),('indices',got.indices,want.indices),('data',got.data,want.data)] if issparse(want) else [('dense',got,want)]
                for field,a,b in fields:
                    if field in ['indptr','indices']:np.testing.assert_array_equal(a,b)
                    else:np.testing.assert_allclose(a,b,atol=3.e-14,rtol=3.e-14,equal_nan=True,err_msg=str((index,c,key)))
                    finite=np.isfinite(a)&np.isfinite(b)
                    if np.any(finite):error=max(error,float(np.max(abs(a[finite]-b[finite]))))
                    values+=a.size;checks.append(dict(fixture=index,field=key+'_'+field,passed=True))
        configs.append(c)
    assert sha(exe)==digest;root=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_values=values,max_absolute_error=error,configurations=configs,
        checks=checks,source_rejections=rejections,source_warnings=source_warnings,
        executable_sha256=digest,validator_sha256=sha(__file__),source_sha256={'feature_extraction/text.py':sha(root/'feature_extraction/text.py')}),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'TF-IDF groups passed',flush=True)

if __name__=='__main__':main()
