"""Typed NMI/AMI/HCV and scalar wrappers against sklearn 1.6.1, no certificates."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics import normalized_mutual_info_score,adjusted_mutual_info_score,homogeneity_score,completeness_score,v_measure_score
from sklearn.metrics.cluster import homogeneity_completeness_v_measure
from compare_rand_scores import fixture as label_fixture,typed


def cases():
    kinds=[(0,0),(1,0),(0,1),(1,1),(2,3),(3,2),(4,5),(5,4),(6,1),(1,6)]
    for seed,n,pattern,kind,mode in itertools.product([13,82],[0,1,7,31,64,129],
            ['random','unique','unique_true','perfect','noise'],kinds,[0,1]):
        yield dict(seed=seed,n=n,pattern=pattern,ka=kind[0],kb=kind[1],mode=mode,beta=2.)
    for n,kind,mode in itertools.product([0,1,7],[7,8,9,10,20,21,22],range(7)):
        yield dict(n=n,ka=kind,kb=0,mode=mode)
    for n,pattern,beta,kind in itertools.product([0,1,7],['random','one_true','one_pred','independent'],
            [-1.,-0.,0.,1.e-300,.1,.5,1.,2.,1.e300,np.finfo(float).max,np.inf,np.nan],[(1,2),(5,4)]):
        yield dict(n=n,pattern=pattern,beta=float(beta),ka=kind[0],kb=kind[1],mode=1)
    for n,mode,method in itertools.product([0,1,7],[2,3],[0,1,2,3,4,5,6]):
        yield dict(n=n,ka=1,kb=6,mode=mode,method=method)
    for n,mode in itertools.product([0,1,7],range(7)):
        yield dict(n=n,m=n+1,ka=0,kb=1,mode=mode)
    for mode in [2,3,4,5,6]:yield dict(n=129,pattern='random',ka=5,kb=3,mode=mode)


def fixture(c):
    y,p=label_fixture(c)
    if c.get('pattern')=='unique_true':y=np.arange(len(y))
    if c.get('pattern')=='one_true':y[:]=0
    if c.get('pattern')=='one_pred':p[:]=0
    n=len(y);m=len(p);ka=c['ka'];kb=c['kb'];mode=c['mode'];method=c.get('method',0);beta=c.get('beta',1.)
    a=typed(y,ka);b=typed(p,kb)
    if ka==20:a=y[:,None]
    if ka==21:b=p[:,None]
    if ka==22:a=1
    methods=['min','geometric','arithmetic','max','invalid','MIN']
    def oracle():
        if mode==0:
            return [float(normalized_mutual_info_score(a,b,average_method=t)) for t in methods[:4]]+[
                float(adjusted_mutual_info_score(a,b,average_method=t)) for t in methods[:4]]
        if mode==1:
            return [float(v) for v in homogeneity_completeness_v_measure(a,b,beta=beta)]+[
                float(homogeneity_score(a,b)),float(completeness_score(a,b)),float(v_measure_score(a,b,beta=beta))]
        if mode in [2,3]:
            f=adjusted_mutual_info_score if mode==2 else normalized_mutual_info_score
            return [float(f(a,b,**({'average_method':methods[method-1]} if method else {})))]
        if mode==4:return [float(homogeneity_score(a,b))]
        if mode==5:return [float(completeness_score(a,b))]
        return [float(v_measure_score(a,b,beta=beta))]
    text=f'{n} {m} {ka} {kb} {mode} {method} {beta:.17g}\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,p))+'\n'
    return text,oracle


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);ap.add_argument('--limit',type=int)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(a.executable)
    configs=list(cases())
    if a.limit:configs=configs[:a.limit]
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                 '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))]
            if a.limit:cmd+=['--limit',str(a.limit)]
            proc=subprocess.run(cmd,stdin=subprocess.DEVNULL);r=json.loads(report.read_text())
            assert proc.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==binary_hash and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        report=dict(parts[0],records=records,configurations=len(records),accepted=sum(p['accepted'] for p in parts),
                    paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==binary_hash
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Typed cluster information:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        text,oracle=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        expected=error=native=None;diff=[]
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');expected=oracle()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            native=np.loadtxt(out,ndmin=1).tolist()
            if not np.allclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('value')
            elif any(x==y==0 and np.signbit(x)!=np.signbit(y) for x,y in zip(native,expected)):diff.append('zero_sign')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'typed cluster-information fixtures',flush=True)
    sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent;np_root=Path(np.__file__).parent
    sources=[sk/'metrics/cluster/_supervised.py',sk/'utils/validation.py',*sk.glob('metrics/cluster/_expected_mutual_info_fast*.pyd'),
             *sc.glob('special/_special_ufuncs*.pyd'),*np_root.glob('_core/_multiarray_umath*.pyd')]
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        numerical_certificates=0,accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Typed cluster information:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
