"""Inclusive nu endpoint and adjacent float against sklearn, with rejected fits."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn,scipy
from sklearn.svm import OneClassSVM
from compare_oneclass_libsvm import arrays,csr_payload
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for fmt,kernel,seed,nu,weight,shrinking,cap in itertools.product(range(3),['linear','rbf','poly','sigmoid'],[7,42],[1.,np.nextafter(1.,0.)],['unit','binary','tail2','tail7','zero_tail2'],[False,True],[0,1,31]):
        for layout in (range(4) if fmt==1 else [0]):
            yield dict(fmt=fmt,kernel=kernel,seed=seed,nu=nu,weight=weight,shrinking=shrinking,max_iter=cap,layout=layout,n=18,p=4,tol=1e-8,gamma=.4,coef0=.2,kind='ordinary',weighted=0)


def fixture(c):
    x,q,w=arrays(c);w[:]=1
    if c['weight']=='binary':w[:]=np.resize([.5,1.,2.],len(w))
    if c['weight'] in ['tail2','zero_tail2']:w[-1]=.2
    if c['weight']=='tail7':w[-1]=.7
    if c['weight']=='zero_tail2':w[::7]=0
    # The Source initializer is unbounded in its row index. These exact input
    # families exhaust the target within allocated rows; never invoke undefined
    # out-of-bounds Source initialization to generate an oracle.
    positive=w[w>0];remaining=0.
    for value in positive:remaining+=value*c['nu']
    for value in positive:remaining-=min(value,remaining)
    assert remaining==0,(c,remaining)
    sparse=c['fmt']==1;pre=c['fmt']==2
    header=[c['fmt'],x.shape[0],x.shape[1],q.shape[0],'precomputed' if pre else c['kernel'],c['nu'],c['gamma'],c['coef0'],2,c['tol'],c['max_iter'],0,int(c['shrinking'])]
    payload='1\n'+' '.join(map(str,header))+'\n'
    if sparse:payload+=csr_payload(x)+csr_payload(q)
    else:
        for a in [x,q]:payload+=' '.join(format(v,'.17g') for v in np.asarray(a).ravel(order='F'))+'\n'
    payload+=' '.join(format(v,'.17g') for v in w)+'\n'
    e=OneClassSVM(kernel='precomputed' if pre else c['kernel'],gamma=c['gamma'],coef0=c['coef0'],degree=2,nu=c['nu'],tol=c['tol'],max_iter=c['max_iter'],shrinking=c['shrinking'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:e.fit(x.copy(),sample_weight=w)
        except ValueError as err:
            assert 'not finite' in str(err),str(err)
            return None,payload,dict(type='ValueError',message=str(err)),None
        original=np.flatnonzero(w>0)[e.support_]
        v=dict(support=e.support_,support_original=original,n_support=[e.support_vectors_.shape[0]] if sparse else e.n_support_,dual_coef=e.dual_coef_.toarray() if sparse else e.dual_coef_,intercept=e.intercept_,offset=e.offset_,gamma=[e._gamma],coef=(e.coef_.toarray() if sparse else e.coef_) if c['kernel']=='linear' and not pre else [],vectors=[] if sparse else e.support_vectors_,sv_indptr=e.support_vectors_.indptr+1 if sparse else [],sv_indices=e.support_vectors_.indices+1 if sparse else [],sv_data=e.support_vectors_.data if sparse else [],train=e.decision_function(x),query=e.decision_function(q),train_raw=e.score_samples(x),query_raw=e.score_samples(q),predict=e.predict(q),fit_predict=e.predict(x),status=[e.fit_status_],native_iterations=[e.n_iter_])
        if sparse:v.update(dense_query=e.decision_function(q.toarray()),dense_predict=e.predict(q.toarray()))
        expected={k:np.asarray(value,dtype=float).ravel(order='F') for k,value in v.items()}
        alpha=np.zeros(len(w));alpha[original]=expected['dual_coef']
        assert np.all(alpha>=0) and np.all(alpha<=w+1e-14)
        assert abs(sum(alpha)-c['nu']*sum(w))<1e-12
    return expected,payload,None,dict(mass=float(sum(alpha)),target=float(c['nu']*sum(w)),positive_rows=len(positive),native_expected_iterations=int(e.n_iter_))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    records=[];maximum={};groups=0;accepted=rejected=0;digest=sha(args.executable) if args.executable else None;inputs=hashlib.sha256();outputs=hashlib.sha256()
    for i,c in enumerate(fixtures()):
        want,data,error,certificate=fixture(c);diff=[];got={};accepted+=want is not None;rejected+=want is None
        rec=dict(index=i,case=c,source_error=error,certificate=certificate)
        if args.executable:
            inputs.update(data.encode());run=subprocess.run([str(args.executable)],input=data,capture_output=True,text=True)
            outputs.update((run.stdout+run.stderr).encode())
            if error:
                message=run.stdout+run.stderr
                if not(run.returncode!=0 and 'fscikit-learn: LIBSVM unbounded threshold' in message and 'SIGFPE' not in message and 'Fortran runtime error' not in message):diff.append('rejection')
                rec.update(native_returncode=run.returncode,native_message=message)
            elif run.returncode:
                diff.append('native_failure');rec.update(native_returncode=run.returncode,native_message=run.stdout+run.stderr)
            else:
                lines=iter(run.stdout.splitlines())
                for line in lines:
                    parts=line.split()
                    if not parts or parts[0] in ['BEGIN','END']:continue
                    values=np.fromstring(next(lines),sep=' ');assert len(values)==int(parts[1]);got[parts[0]]=values
                if got.keys()!=want.keys()|{'native_kkt'}:diff.append('fields')
                for key in want.keys()&got.keys():
                    groups+=1;v=got[key];expected=want[key]
                    exact=key in ['support','support_original','n_support','sv_indptr','sv_indices','predict','fit_predict','dense_predict','status','native_iterations']
                    if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-10):diff.append(key)
                    if v.shape==expected.shape:maximum[key]=max(maximum.get(key,0),float(np.max(abs(v-expected),initial=0)))
                if 'dual_coef' in got:
                    alpha=got['dual_coef'];assert abs(sum(alpha)-certificate['target'])<1e-12
                if diff:rec['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in want and k in got}
        rec['differences']=diff;records.append(rec)
        if i%96==0:print(i+1,'endpoint configurations checked',flush=True)
    assert len(records)==2880
    if digest:assert sha(args.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=args.executable is None,configurations=len(records),accepted=accepted,rejected=rejected,groups=groups,records=records,max_absolute_errors=maximum,failures=[r['index'] for r in records if r['differences']],versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=inputs.hexdigest(),output_sha256=outputs.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'svm/_classes.py',root/'svm/_base.py',root/'svm/src/libsvm/svm.cpp',*list((root/'svm').glob('_libsvm*.pyd'))]})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',accepted,'accepted;',rejected,'rejected;',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:12]


if __name__=='__main__':main()
