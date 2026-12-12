"""Raw sklearn 1.6.1 CompoundKernel contracts, including stacking rejections."""
from pathlib import Path
import argparse, hashlib, json, subprocess
import numpy as np
import sklearn
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel as W, ConstantKernel as C, DotProduct as D, RationalQuadratic as RQ, ExpSineSquared as E, CompoundKernel

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    cases=[]
    for seed in [7,42]:
        for p in [1,3,5]:
            for code in range(10):
                for fixed in [0,1,2]:
                    for operation in [0,1,3]:
                        cases.append(dict(seed=seed,p=p,code=code,fixed=fixed,operation=operation))
    for code in [0,4,7]:
        cases.append(dict(seed=7,p=3,code=code,fixed=0,operation=2))
    return cases

def children(c):
    p=c['p'];f='fixed' if c['fixed']==1 else (1.e-5,1.e5)
    factories={0:lambda:[W(.2,f),RBF(.8,f)],1:lambda:[RBF([.8]*p,f),Matern([1.1]*p,f,nu=1.5)],2:lambda:[C(1.3,f)*RBF(.8,f),RQ(.7,.9,f,f)],3:lambda:[RBF([.8]*p,f),C(1.3,f)],4:lambda:[D(.2,f),W(.1,f)+RBF(.8,f)],5:lambda:[RBF(.8,'fixed'),W(.2,'fixed')],6:lambda:[Matern(.8,f,nu=2.5)],7:lambda:[],8:lambda:[RBF(.8,f)**2,W(.2,f)],9:lambda:[E(.8,1.2,f,f),Matern([.8]*p,f,nu=.5)]}
    kernels=factories[c['code']]()
    if c['fixed']==2 and kernels:kernels[-1]=W(.2,'fixed')
    for i,k in enumerate(kernels,1):
        changes={name:(.02*i,2.*i) for name,value in k.get_params().items() if name.endswith('_bounds') and not isinstance(value,str)}
        k.set_params(**changes)
    return kernels

def data(c):
    rng=np.random.RandomState(c['seed']);return rng.normal(size=(5,c['p'])),rng.normal(size=(3,c['p']))

def encode(c):
    x,y=data(c)
    return f"5 3 {c['p']} {c['code']} {c['fixed']} {c['operation']}\n"+'\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,y])+'\n'

def source(c):
    x,y=data(c);kernel=CompoundKernel(children(c))
    try:
        result=dict(accepted=True,stationary=bool(kernel.is_stationary()),vector_input=bool(kernel.requires_vector_input))
        if c['operation']==2:return result
        result.update(matrix=kernel(x).tolist(),cross=kernel(x,y).tolist(),diag=kernel.diag(x).tolist())
        if c['operation']!=3:result.update(theta=kernel.theta.tolist(),bounds=kernel.bounds.tolist())
        if c['operation']==1:result['gradient']=kernel(x,eval_gradient=True)[1].tolist()
        result['shapes']={field:list(np.shape(value)) for field,value in [('matrix',kernel(x)),('cross',kernel(x,y)),('diag',kernel.diag(x))]}
        if c['operation']!=3:result['shapes'].update(theta=list(kernel.theta.shape),bounds=list(kernel.bounds.shape))
        if c['operation']==1:result['shapes']['gradient']=list(kernel(x,eval_gradient=True)[1].shape)
        return result
    except Exception as error:return dict(accepted=False,error_type=type(error).__name__,message=str(error))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
    assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(sklearn.__file__).parent/'gaussian_process/kernels.py']
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_compound_driver.f90'),source_hashes={str(p):sha(p) for p in sources},cases=[],failures=[],matching_rejections=[])
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','source_generated']
        for key in ['sklearn','numpy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        cache={c['case']:c for c in old['cases']}
    if args.executable:report['executable_sha256']=sha(args.executable)
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures(),1):
        case=str(number);path=out/(case+'.txt');path.write_text(encode(c));h=sha(path)
        if cache:
            previous=cache[case];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(case+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n')
        item=dict(case=case,fixture=c,input_sha256=h,source=expected)
        if not args.source_only:
            output=out/(case+'_actual.txt');native=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
            log=native.stdout+native.stderr;(out/(case+'_native.log')).write_text(log);item['native_returncode']=native.returncode
            if not expected['accepted']:
                if native.returncode and 'fscikit-learn:' in log and 'Fortran runtime error' not in log and 'SIGFPE' not in log:report['matching_rejections'].append(case)
                else:report['failures'].append(dict(case=case,field='rejection',log=log))
            elif native.returncode:report['failures'].append(dict(case=case,field='execution',log=log))
            else:
                lines=output.read_text().splitlines()
                if c['operation']==2:
                    stationary,vector=map(int,lines[0].split());actual=dict(stationary=bool(stationary),vector_input=bool(vector))
                else:
                    assert len(lines)==7
                    n,m,k,d,g,br,bc,stationary,vector=map(int,lines[0].split());vec=lambda i:np.fromstring(lines[i],sep=' ')
                    actual=dict(stationary=bool(stationary),vector_input=bool(vector),matrix=vec(1).reshape((n,n,k),order='F'),cross=vec(2).reshape((n,m,k),order='F'),diag=vec(3).reshape((n,k),order='F'),theta=vec(4),bounds=vec(5).reshape((br,bc),order='F'))
                    if c['operation']==3:
                        del actual['theta'];del actual['bounds']
                    if c['operation']==1:actual['gradient']=vec(6).reshape((n,n,g,k),order='F')
                for field,value in actual.items():
                    target=np.array(expected[field]).reshape(expected['shapes'][field]) if field in expected.get('shapes',{}) else expected[field]
                    if np.shape(value)!=np.shape(target) or not np.allclose(value,target,atol=2.e-12,rtol=2.e-12):report['failures'].append(dict(case=case,field=field))
                item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if number%50==0:save();print(number,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('source_generated' if args.source_only else 'passed');save()
    print(len(report['cases']),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
