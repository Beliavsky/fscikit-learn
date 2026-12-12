"""Raw sklearn 1.6.1 GP kernel child and named-bound parameter references."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(key,'1')
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import VotingClassifier,BaggingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE,SelectFromModel,SequentialFeatureSelector
from sklearn.base import clone
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixtures():
    variants=[]
    bounds=np.column_stack([[.1,.2,.3],[1.,2.,3.]])
    targets=[(0,'length_scale',1),(1,'length_scale',3),(2,'k1__k1__constant_value',1),(2,'k1__k2__length_scale',3),(2,'k2__noise_level',1),(3,'k1__k1__k1__alpha',1),(3,'k1__k1__k1__length_scale',1),(3,'k1__k1__k2__length_scale',1),(3,'k1__k1__k2__periodicity',1),(3,'k1__k2__sigma_0',1),(3,'k2__noise_level',1),(5,'k1__k2__length_scale',3),(5,'k2__noise_level',1),(6,'sigma_0',1),(7,'noise_level',1),(8,'constant_value',1),(9,'alpha',1),(9,'length_scale',1),(10,'length_scale',1),(10,'periodicity',1),(11,'length_scale',3),(4,'kernel__k1__k2__length_scale',3)]
    for base,path,width in targets:
        key='kernel__'+path+'_bounds'
        variants.extend([(base,[[(key,6,[.02,2.])]]),(base,[[(key,4,'fixed')]]),(base,[[(key,4,'fixed')],[(key,6,[.02,2.])]])])
        if width==3:variants.extend([(base,[[(key,8,bounds)]]),(base,[[(key,8,bounds)],[(key,4,'fixed')],[(key,8,2*bounds)]])])
    children=[(2,'k1__k2',12,'length_scale_bounds'),(2,'k1',13,'k2__noise_level_bounds'),(2,'k2',0,'length_scale_bounds'),(4,'kernel__k1__k2',14,'length_scale_bounds'),(4,'kernel',13,'k2__noise_level_bounds'),(3,'k1__k1__k1',1,'length_scale_bounds'),(3,'k1__k1__k2',16,'noise_level_bounds')]
    for base,path,code,bound in children:
        key='kernel__'+path
        variants.append((base,[[(key,7,code)]]))
        variants.append((base,[[(key,7,code),(key+'__'+bound,6,[.1,3.])]]))
    variants.extend([
        (2,[[('kernel__k1__k1__constant_value_bounds',6,[.2,2.]),('kernel__k2__noise_level_bounds',4,'fixed')],[('kernel__k1__k2',7,1),('kernel__k1__k2__length_scale_bounds',8,bounds)]]),
        (14,[[('kernel__length_scale',1,.8),('kernel__length_scale_bounds',6,[.2,2.])],[('kernel__length_scale',6,[.5,.8,1.1]),('kernel__length_scale_bounds',8,bounds)]]),
        (11,[[('kernel__length_scale',1,1.2),('kernel__length_scale_bounds',4,'fixed')]]),
        (0,[[('kernel__length_scale',6,[.5,.8,1.1]),('kernel__length_scale_bounds',8,bounds)],[('kernel__length_scale_bounds',6,[.2,2.])],[('kernel__length_scale',1,.8)]]),
        (4,[[('kernel__kernel__k1',7,13),('kernel__kernel__k1__k1__sigma_0_bounds',4,'fixed'),('kernel__kernel__k2__noise_level_bounds',6,[0.,2.])]])
    ])
    errors=[(1,[[('kernel__length_scale_bounds',8,bounds[:2])]]),(1,[[('kernel__length_scale_bounds',8,bounds[:,:1])]]),(0,[[('kernel__nu_bounds',6,[.1,2.])]]),(0,[[('kernel__length_scale_bounds',4,'bounded')]]),(2,[[('kernel__k2__k1',7,0)]]),(2,[[('kernel__k1',1,2.)]]),(2,[[('kernel__k1',5,None)]]),(0,[[('kernel__length_scale_bounds',6,[.1,1.,2.])]])]
    rows=[]
    for seed in [7,42]:
        for prefix in [0,1]:
            for reverse in [0,1]:
                for base,phases in variants+errors:
                    rows.append(dict(case=str(len(rows)+1),seed=seed,prefix=prefix,reverse=reverse,base=base,phases=phases))
    return rows

def arrays(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(8,3));q=rng.normal(size=(4,3));y=np.sin(x[:,0])+.3*x[:,1]
    return x,q,y

def encode(c):
    x,q,y=arrays(c);lines=[' '.join(map(str,[len(x),x.shape[1],len(q),c['base'],c['prefix'],len(c['phases'])]))]
    lines+=[' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,q,y]]
    for phase in c['phases']:
        items=phase[::-1] if c['reverse'] else phase;lines.append(str(len(items)))
        for name,kind,value in items:
            name=('gp__' if c['prefix'] else '')+name
            numbers=np.array(value,dtype=float) if kind in [6,8] else None
            rows,cols=(len(numbers),1) if kind==6 else (numbers.shape if kind==8 else (1,1))
            lines.append(f'{name} {kind} {rows} {cols}')
            if kind in [6,8]:lines.append(' '.join(format(v,'.17g') for v in numbers.ravel(order='F')))
            else:lines.append('none' if kind==5 else str(value))
    return '\n'.join(lines)+'\n'

def make_kernel(code):
    from sklearn.gaussian_process.kernels import RBF,Matern,ConstantKernel as C,WhiteKernel as W,RationalQuadratic as RQ,ExpSineSquared as E,DotProduct as D
    bounds=np.column_stack([[.1,.2,.3],[1.,2.,3.]])
    factories={0:lambda:RBF(1.2),1:lambda:Matern([.5,.8,1.1],nu=1.5),2:lambda:C(1.3)*RBF([.5,.8,1.1])+W(.03),3:lambda:(RQ(.7,.8)*E(.9,1.2)+D(.5))+W(.03),4:lambda:make_kernel(2)**2,5:lambda:C(1.3)*Matern([.5,.8,1.1],'fixed',nu=1.5)+W(.03,'fixed'),6:lambda:D(.5),7:lambda:W(.03),8:lambda:C(1.3),9:lambda:RQ(.7,.8),10:lambda:E(.9,1.2),11:lambda:RBF([.5,.8,1.1],'fixed'),12:lambda:Matern(1.2,nu=2.5),13:lambda:D(.4)+W(.01),14:lambda:RBF([.4,.7,.9],bounds),15:lambda:RBF(.8,(.2,2.)),16:lambda:W(.05,'fixed')}
    return factories[code]()

def source(c):
    from sklearn.gaussian_process import GaussianProcessRegressor
    x,q,y=arrays(c);reg=GaussianProcessRegressor(kernel=make_kernel(c['base']),alpha=.1,optimizer=None)
    model=Pipeline([('scale',StandardScaler()),('gp',reg)]) if c['prefix'] else reg
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            for phase in c['phases']:
                items=phase[::-1] if c['reverse'] else phase;params={}
                for name,kind,value in items:
                    name=('gp__' if c['prefix'] else '')+name
                    params[name]=make_kernel(value) if kind==7 else (np.array(value) if kind in [6,8] else value)
                model.set_params(**params)
            kernel=reg.kernel;k,gradient=kernel(x,eval_gradient=True);theta=kernel.theta;bounds=kernel.bounds
            reg.fit(x,y);prediction,sd=reg.predict(q,return_std=True);likelihood,lml_gradient=reg.log_marginal_likelihood(theta,eval_gradient=True)
            result=dict(accepted=True,matrix=k.tolist(),cross=kernel(x,q).tolist(),diagonal=kernel.diag(q).tolist(),theta=theta.tolist(),bounds=bounds.tolist(),gradient=gradient.tolist(),prediction=prediction.tolist(),std=sd.tolist(),likelihood=float(likelihood),likelihood_gradient=lml_gradient.tolist())
        except Exception as error:result=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    result['warnings']=[dict(category=item.category.__name__,message=str(item.message)) for item in caught]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['gaussian_process/_gpr.py','gaussian_process/kernels.py','base.py','pipeline.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_kernel_parameters_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},cases=[],failures=[],matching_rejections=[],native_bound_shape_guards=[])
    if args.executable:report['executable_sha256']=sha(args.executable)
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','passed_with_bound_shape_guards','source_generated']
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        cache={c['case']:c for c in old['cases']}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save();rows=[]
    for i,c in enumerate(fixtures(),1):
        data=encode(c);path=out/(c['case']+'.txt');path.write_text('1\n'+data);h=sha(path)
        if cache:
            previous=cache[c['case']];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(c['case']+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n');rows.append((c,path,h,expected,data))
        if i%100==0:print(i,'Source composition cases prepared',flush=True)
    if args.source_only:
        report['cases']=[dict(case=c['case'],input_sha256=h,source=expected) for c,path,h,expected,data in rows];report['status']='source_generated';save();return
    accepted=[r for r in rows if r[3]['accepted']];batch=out/'accepted_batch.txt';output=out/'accepted_batch_actual.txt';batch.write_text(str(len(accepted))+'\n'+''.join(r[4] for r in accepted))
    process=subprocess.run([str(args.executable),str(batch),str(output)],capture_output=True,text=True);(out/'accepted_batch_native.log').write_text(process.stdout+process.stderr);outputs={}
    if process.returncode==0:
        lines=iter(output.read_text().splitlines())
        for i,row in enumerate(accepted,1):
            block=[next(lines) for _ in range(11)];assert int(block[0].split()[0])==i;outputs[row[0]['case']]='\n'.join(block)+'\n'
        assert list(lines)==[]
    for i,(c,path,h,expected,data) in enumerate(rows,1):
        output=out/(c['case']+'_actual.txt')
        if c['case'] in outputs:output.write_text(outputs[c['case']]);native=process
        else:native=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
        (out/(c['case']+'_native.log')).write_text(native.stdout+native.stderr)
        item=dict(case=c['case'],input_sha256=h,source=expected,native_returncode=native.returncode)
        if not expected['accepted']:
            if native.returncode and 'fscikit-learn:' in native.stdout+native.stderr:report['matching_rejections'].append(c['case'])
            else:report['failures'].append(dict(case=c['case'],field='rejection',message=native.stdout+native.stderr))
        elif native.returncode:
            shape=np.array(expected.get('bounds',[])).shape
            message=native.stdout+native.stderr
            if len(shape)==2 and shape[1]!=2 and 'fscikit-learn: GP named bounds require two columns' in message:
                report['native_bound_shape_guards'].append(dict(case=c['case'],source_accepted=True,source_bounds_shape=list(shape),native_rejection='GP named bounds require two columns',scope='existing native two-column bounds invariant'))
            else:report['failures'].append(dict(case=c['case'],field='native_execution',message=message))
        else:
            lines=output.read_text().splitlines();assert len(lines)==11
            identity,n,m,d=map(int,lines[0].split());vec=lambda i:np.fromstring(lines[i],sep=' ')
            actual=dict(matrix=vec(1).reshape((n,n),order='F').tolist(),cross=vec(2).reshape((n,m),order='F').tolist(),diagonal=vec(3).tolist(),theta=vec(4).tolist(),bounds=vec(5).reshape((d,2),order='F').tolist(),gradient=vec(6).reshape((n,n,d),order='F').tolist(),prediction=vec(7).tolist(),std=vec(8).tolist(),likelihood=float(lines[9]),likelihood_gradient=vec(10).tolist())
            for field,value in actual.items():
                good=np.allclose(value,expected[field],atol=2.e-7,rtol=2.e-7,equal_nan=True)
                if not good:report['failures'].append(dict(case=c['case'],field=field))
            item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if i%100==0:save();print(i,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('passed_with_bound_shape_guards' if report['native_bound_shape_guards'] else 'passed');save();print(len(rows),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
