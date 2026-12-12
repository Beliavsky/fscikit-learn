"""SpectralEmbedding terminal Pipeline, CSR and custom-score search comparisons."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,scipy.sparse as sp
import sklearn
from sklearn.manifold import SpectralEmbedding
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.model_selection import GridSearchCV
from sklearn.metrics.pairwise import euclidean_distances,rbf_kernel
from sklearn.utils import get_tags
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def terminal(model):
    while isinstance(model,Pipeline):model=model.steps[-1][1]
    return model
def score(model,x,y=None):return -float(np.sum(terminal(model).embedding_**2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True);assert sklearn.__version__=='1.6.1'
    files={inspect.getsourcefile(o) for o in [SpectralEmbedding,Pipeline,StandardScaler,GridSearchCV]}
    report=dict(status='running',source_hashes={p:sha(p) for p in files},source_version=sklearn.__version__,cases=[],failures=[],source_guards=[])
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    x=np.array([[np.sin(.31*i)+.1*i,np.cos(.17*i),np.sin(.53*i)] for i in range(1,19)]);y=np.arange(1,19)
    cases=[(kind,storage,affinity,solver,seed) for kind in range(1,6) for storage in ([0,1] if kind<=3 else [0]) for affinity in range(1,5) for solver in [1,2] for seed in [0,42]]
    for number,(kind,storage,affinity,solver,seed) in enumerate(cases,1):
        label=f'case_{number:03}';path=out/(label+'_input.txt');path.write_text(f'{kind} {storage} {affinity} {solver} {seed}\n')
        current=dict(case=number,kind=kind,storage=storage,affinity=affinity,solver=solver,seed=seed,input_sha256=sha(path));report['cases'].append(current)
        method=['rbf','nearest_neighbors','precomputed','precomputed_nearest_neighbors'][affinity-1]
        base=SpectralEmbedding(n_neighbors=5,gamma=.4,random_state=seed,affinity=method,eigen_solver='arpack' if solver==1 else 'lobpcg')
        data=rbf_kernel(x,gamma=.4) if affinity==3 else (euclidean_distances(x) if affinity==4 else x)
        if storage:data=sp.csr_matrix(data)
        graph=Pipeline([('scale',StandardScaler(with_mean=not storage)),('map',base)]) if affinity<=2 else Pipeline([('map',base)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if kind==1:
                graph.fit(data,y);model=terminal(graph);z=model.embedding_;parts=[np.array([model.n_features_in_])]
            elif kind==2:z=graph.fit_transform(data);parts=[np.array([z.shape[1]])]
            elif kind==3:
                outer=Pipeline([('nested',graph)]);z=outer.fit_transform(data);parts=[np.array([-score(outer,data)])]
            else:
                estimator=base if kind==4 else graph;prefix='' if kind==4 else 'map__'
                search=GridSearchCV(estimator,{prefix+'n_components':[1,2]},cv=3,scoring=score).fit(data,y)
                parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],np.array([search.best_index_,search.best_score_])]
                z=terminal(search.best_estimator_).embedding_
        parts.append(z@z.T);expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(out/(label+'_source.txt'),expected)
        current['source_warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        result=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True);output=result.stdout+result.stderr;(out/(label+'_actual.txt')).write_text(output)
        if result.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
        actual=np.fromstring(output,sep=' ')
        if actual.shape!=expected.shape:report['failures'].append(dict(case=number,reason='output width'));save();continue
        current['max_difference']=float(np.max(abs(actual-expected)))
        if not np.allclose(actual,expected,rtol=3e-7,atol=3e-8):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_difference']))
        save()
    for affinity in ['precomputed','precomputed_nearest_neighbors']:assert get_tags(SpectralEmbedding(affinity=affinity)).input_tags.pairwise
    source_guards={
        'intermediate':lambda:Pipeline([('map',SpectralEmbedding()),('scale',StandardScaler())]).fit(x),
        'weights':lambda:Pipeline([('map',SpectralEmbedding(affinity='rbf'))]).fit_transform(x,map__sample_weight=np.ones(18)),
        'union':lambda:FeatureUnion([('map',SpectralEmbedding())]).fit_transform(x),
        'neighbors_zero':lambda:SpectralEmbedding(n_neighbors=0).fit(x),
        'tol_negative':lambda:SpectralEmbedding(eigen_tol=-1).fit(x),
        'transform':lambda:Pipeline([('map',SpectralEmbedding(affinity='rbf'))]).fit(x).transform(x),
        'names':lambda:Pipeline([('map',SpectralEmbedding(affinity='rbf'))]).fit(x).get_feature_names_out(),
    }
    for name,action in source_guards.items():
        try:action()
        except (ValueError,TypeError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
        else:raise AssertionError('Source accepted '+name)
    report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(cases)} spectral composition cases, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
