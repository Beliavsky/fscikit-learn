"""CSR weighted two-pass and online moments against installed sklearn Cython."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils.sparsefuncs import mean_variance_axis,incr_mean_variance_axis
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exact(a,b):
    a=np.asarray(a);b=np.asarray(b)
    assert a.dtype==b.dtype and a.shape==b.shape,(a.dtype,b.dtype,a.shape,b.shape)
    assert np.array_equal(a,b,equal_nan=True),(a,b)
    if a.dtype.kind=='f':assert np.array_equal(np.signbit(a[a==0]),np.signbit(b[b==0])),(a,b)

def fixtures():
    rng=np.random.RandomState(705);cases=[]
    shapes=[(0,0),(0,3),(3,0),(1,1),(2,3),(3,2),(7,11),(17,31),(129,7),(257,3)]
    for nr,nc in shapes:
        for raw in [False,True]:
            if raw:
                count=0 if nr*nc==0 else min(131,3*nr*nc)
                rows=np.sort(rng.randint(0,max(1,nr),count));ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=nr))].astype(np.int32)
                cols=rng.randint(0,max(1,nc),count).astype(np.int32);data=rng.choice([-3.,-0.,1.,2.,7.,1e15,-1e15,np.nan,np.inf,-np.inf],count)
                x=sp.csr_matrix((data,cols,ptr),shape=(nr,nc))
            else:
                a=rng.normal(size=(nr,nc));a[rng.random_sample((nr,nc))<.6]=0
                x=sp.csr_matrix(a)
            for axis in [0,1]:
                red=nr if axis==0 else nc;out=nc if axis==0 else nr
                weights=[None,np.ones(red),np.zeros(red),rng.uniform(.1,2,red),rng.choice([-2.,0.,1.,3.],red),
                    np.full(red,.1),np.full(red,-0.)]
                if red:
                    w=np.ones(red);w[0]=np.nan;weights.append(w)
                    w=np.ones(red);w[-1]=np.inf;weights.append(w)
                for w in weights+[np.ones(red+3)]:
                    cases.append(dict(x=x,axis=axis,mode=0,w=w))
                for w in weights+[.1,0.,-1.,2.,np.nan,np.inf,-np.inf]:
                    for state in ['zero','positive','mixed','negative','nan']:
                        lm=rng.normal(size=out);lv=rng.uniform(0,2,out)
                        ln=np.zeros(out) if state=='zero' else np.full(out,3.) if state=='positive' else np.arange(out,dtype=float)%4 if state=='mixed' else -np.ones(out) if state=='negative' else np.full(out,np.nan)
                        cases.append(dict(x=x,axis=axis,mode=1,w=w,lm=lm,lv=lv,ln=ln,nt=1))
                # Scalar / broadcast and alternate typed count adapters.
                for nt,value in [(0,np.float64(2)),(1,np.array([2.])),(2,np.full(out,2,dtype=np.int64)),
                    (3,np.full(out,2,dtype=np.int32)),(4,np.full(out,True,dtype=bool)),(5,np.full(out,2,dtype=np.float32)),
                    (6,np.full(out,2,dtype=np.int8)),(7,np.full(out,2,dtype=np.int16))]:
                    cases.append(dict(x=x,axis=axis,mode=1,w=None,lm=np.zeros(out),lv=np.ones(out),ln=value,nt=nt))
    # Larger sums expose NumPy's pairwise grouping, with strided weight inputs.
    for length in [7,8,127,128,129,257,8193]:
        x=sp.csr_matrix((np.array([1.,2.,3.]),np.array([0,1,2],np.int32),np.r_[np.array([0,3],np.int32),np.full(length-1,3,np.int32)]),shape=(length,3))
        base=rng.uniform(-2,3,2*length);w=base[::2]
        cases.append(dict(x=x,axis=0,mode=0,w=w))
        cases.append(dict(x=x,axis=0,mode=1,w=.1,lm=np.zeros(3),lv=np.ones(3),ln=np.array([2.,3.,4.]),nt=1))
    for values in [[np.nan,np.nan,2.,-1.,4.],[2.,-1.,3.,-0.,4.],[1e16,1.,-1e16,2.,3.]]:
        x=sp.csr_matrix((values,[0,0,1,1,2],[0,4,4,5]),shape=(3,4))
        for axis in [0,1]:
            out=x.shape[1-axis]
            cases.append(dict(x=x,axis=axis,mode=0,w=None))
            cases.append(dict(x=x,axis=axis,mode=1,w=.3,lm=np.arange(out,dtype=float),lv=np.ones(out),ln=np.ones(out),nt=1))
    for nr in [1,2,3]:
        x=sp.csr_matrix(np.arange(1,nr+1,dtype=float).reshape(-1,1))
        for weight in [-.1,-.3,-.49,-.5,np.nextafter(-1.,0.),-1.,np.nextafter(-1.,-np.inf)]:
            for old in [0.,2.]:
                cases.append(dict(x=x,axis=0,mode=1,w=weight,lm=np.zeros(1),lv=np.ones(1),ln=np.array([old]),nt=1))
    for total in [np.nextafter(float(2**64),0.),float(2**64),np.nextafter(float(2**64),np.inf)]:
        x=sp.csr_matrix([[1.],[2.]])
        cases.append(dict(x=x,axis=0,mode=1,w=total/2,lm=np.zeros(1),lv=np.ones(1),ln=np.zeros(1),nt=1))
    x=sp.csr_matrix(np.eye(3))
    for value in [2**53+1,np.iinfo(np.int64).max]:
        cases.append(dict(x=x,axis=0,mode=1,w=None,lm=np.arange(3,dtype=float),lv=np.ones(3),ln=np.full(3,value,dtype=np.int64),nt=2))
    for w in [np.full(3,1e19),np.array([np.finfo(float).max,np.finfo(float).max,-np.finfo(float).max])]:
        cases.append(dict(x=x,axis=0,mode=1,w=w,lm=np.zeros(3),lv=np.ones(3),ln=np.ones(3),nt=1))
        cases.append(dict(x=x,axis=0,mode=0,w=w))
    cases += [dict(x=x,axis=2,mode=0,w=None),dict(x=x,axis=-1,mode=0,w=None)]
    for variant in ['stat_size','count_size','weight_size','nan_weight','inf_weight']:
        c=dict(x=x,axis=0,mode=1,w=None,lm=np.zeros(3),lv=np.ones(3),ln=np.ones(3),nt=1)
        if variant=='stat_size':c.update(lm=np.zeros(2),lv=np.ones(2))
        if variant=='count_size':c['ln']=np.ones(2)
        if variant=='weight_size':c['w']=np.ones(2)
        if variant=='nan_weight':c['w']=np.array([1.,np.nan,2.])
        if variant=='inf_weight':c['w']=np.inf
        cases.append(c)
    return cases

def bits(a):
    a=np.asarray(a);a=np.ascontiguousarray(a.ravel(order='F'))
    if a.dtype.kind=='f':a=a.view(np.int64 if a.dtype.itemsize==8 else np.int32)
    return ' '.join(map(str,map(int,a)))

def encode(c):
    x=c['x'];w=c['w'];wm=0 if w is None else 2 if np.ndim(w)==0 else 1;nw=0 if w is None else np.size(w)
    nt=c.get('nt',0);ln=c.get('ln',np.empty(0));ns=np.size(ln);stat=np.size(c.get('lm',np.empty(0)))
    lines=[f'{c["mode"]} {c["axis"]} {x.shape[0]} {x.shape[1]} {x.nnz} {wm} {nw} {nt} {ns} {stat}',
        ' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),bits(x.data)]
    if w is not None:lines.append(bits(np.asarray(w,dtype=np.float64)))
    if c['mode']:lines += [bits(c['lm']),bits(c['lv']),bits(ln)]
    return lines

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',default='checked');args=ap.parse_args();exe=args.executable.resolve();before=sha(exe);validator_before=sha(__file__)
    cases=fixtures();accepted=[];failures=[];warns=[]
    for index,c in enumerate(cases):
        x=c['x'].copy();kw=dict(axis=c['axis'],weights=c['w'])
        lm=c.get('lm',np.empty(0)).copy();lv=c.get('lv',np.empty(0)).copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if c['mode']:
                    kw.update(last_mean=lm,last_var=lv,last_n=np.copy(c['ln']))
                    wanted=incr_mean_variance_axis(x,**kw)
                else:wanted=mean_variance_axis(x,return_sum_weights=True,**kw)
            except (ValueError,TypeError,OverflowError) as e:failures.append((c,str(e)));continue
        if caught:warns.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        exact(x.data,c['x'].data);assert np.array_equal(x.indptr,c['x'].indptr) and np.array_equal(x.indices,c['x'].indices)
        accepted.append((c,wanted,lm,lv))
    lines=[str(len(accepted))]
    for c,*_ in accepted:lines+=encode(c)
    run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr)
    words=iter(run.stdout.split());checks=[];compared=0;categories={};mutated=0
    def read_ints(n):return np.array([int(next(words)) for _ in range(n)],dtype=np.int64)
    def read_array():return read_ints(int(next(words))).view(np.float64)
    for index,(c,wanted,lm,lv) in enumerate(accepted):
        assert next(words)=='case' and int(next(words))==index+1
        actual=[read_array() for _ in range(3)]
        for field,a,b in zip(['mean','variance','sum_weights'],actual,wanted):
            try:exact(a,b)
            except AssertionError as e:raise AssertionError((index,field,c,a,b)) from e
            compared+=a.size;checks.append(dict(fixture=index,field=field,passed=True))
        if c['mode']:
            for field,b in [('last_mean_mutation',lm),('last_var_mutation',lv)]:
                a=read_array();exact(a,b);compared+=a.size;checks.append(dict(fixture=index,field=field,passed=True))
            mutated+=not(np.array_equal(lm,c['lm'],equal_nan=True) and np.array_equal(lv,c['lv'],equal_nan=True))
        x=c['x'];p=read_ints(x.shape[0]+1)-1;col=read_ints(x.nnz)-1;data=read_array()
        assert np.array_equal(p,x.indptr) and np.array_equal(col,x.indices);exact(data,x.data)
        compared+=p.size+col.size+data.size;checks.append(dict(fixture=index,field='unchanged_raw_CSR',passed=True))
        name=('incremental' if c['mode'] else 'batch')+'_axis'+str(c['axis']);categories[name]=categories.get(name,0)+1
    assert next(words,None) is None;guards=[]
    def check_failure(record):
        c,message=record
        p=subprocess.run([str(exe)],input='\n'.join(['1']+encode(c))+'\n',capture_output=True,text=True)
        expected='axis' if c['axis'] not in [0,1] else 'last statistics' if len(c.get('lm',[]))!=c['x'].shape[1-c['axis']] else 'last_n' if np.size(c.get('ln',[])) not in [1,c['x'].shape[1-c['axis']]] else 'weights'
        assert p.returncode!=0 and expected in p.stdout+p.stderr and 'SIGFPE' not in p.stderr,(message,p.stdout,p.stderr)
        return dict(input_sha256=hashlib.sha256('\n'.join(encode(c)).encode()).hexdigest(),source_message=message,passed=True)
    with ThreadPoolExecutor(max_workers=4) as pool:guards=list(pool.map(check_failure,failures))
    native=[]
    for name,message in [('short_batch_weights','weight buffer'),('invalid_csr','column index')]:
        p=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert p.returncode!=0 and message in p.stdout+p.stderr;native.append(dict(case=name,passed=True))
    assert sha(exe)==before and sha(__file__)==validator_before
    report=dict(verification_complete=True,profile=args.profile,total_fixtures=len(cases),fixtures=len(accepted),
        comparison_groups=len(checks),compared_values=compared,checks=checks,categories=categories,mutated_statistics_cases=mutated,
        all_values_and_signed_zeros_exact=True,source_warning_fixtures=warns,guards=guards,native_guards=native,
        executable_sha256=before,validator_sha256=sha(__file__),source_sha256={p:sha(Path(sklearn.__file__).parent/p)
            for p in ['utils/sparsefuncs.py','utils/sparsefuncs_fast.pyx']})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(accepted),'fixtures /',len(checks),'groups /',compared,'values /',len(guards),'Source guards: PASS',flush=True)
if __name__=='__main__':main()
