"""TSNE terminal Pipeline, CSR and custom-score search comparisons."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,scipy.sparse as sp
import sklearn
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.model_selection import GridSearchCV
from sklearn.metrics.pairwise import euclidean_distances,rbf_kernel
from sklearn.utils import get_tags
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def terminal(model):
    while isinstance(model,Pipeline):model=model.steps[-1][1]
    return model
def score(model,x,y=None):return -float(terminal(model).kl_divergence_)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True);assert sklearn.__version__=='1.6.1'
    files={inspect.getsourcefile(o) for o in [TSNE,Pipeline,StandardScaler,GridSearchCV]}
    report=dict(status='running',source_hashes={p:sha(p) for p in files},source_version=sklearn.__version__,cases=[],failures=[],source_guards=[])
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    x=np.array([[np.sin(.31*i)+.1*i,np.cos(.17*i),np.sin(.53*i)] for i in range(1,19)]);y=np.arange(1,19)
    cases=[(kind,storage,metric,method,seed,init) for kind in range(1,6) for storage in ([0,1] if kind<=3 else [0]) for metric in range(4) for method in [1,2] for seed in [0,42] for init in [0,1,2]
           if not(storage and metric==3 and method==1) and not(init==1 and (storage or metric==3)) and not(init==2 and kind>=4)]
    cases += [(kind,1,4,2,seed,0) for kind in [1,2] for seed in [0,42]]
    for number,(kind,storage,metric,method,seed,init) in enumerate(cases,1):
        label=f'case_{number:03}';path=out/(label+'_input.txt');path.write_text(f'{kind} {storage} {metric} {method} {seed} {init}\n')
        current=dict(case=number,kind=kind,storage=storage,metric=metric,method=method,seed=seed,init=init,input_sha256=sha(path));report['cases'].append(current)
        initialization=['random','pca',np.array([[.001*i,.002*(i%3)] for i in range(1,19)])][init]
        base=TSNE(perplexity=3,early_exaggeration=1,learning_rate=.1,max_iter=300,min_grad_norm=0 if init==2 else 1e10,random_state=seed,init=initialization,
                  metric=['euclidean','manhattan','cosine','precomputed','minkowski'][metric],method='exact' if method==1 else 'barnes_hut')
        data=euclidean_distances(x) if metric==3 else x
        if storage:
            if metric==3:data=sp.csr_matrix((data.ravel(),np.tile(np.arange(18),18),np.arange(0,18*18+1,18)),shape=(18,18))
            else:data=sp.csr_matrix(data)
        graph=Pipeline([('scale',StandardScaler(with_mean=not storage)),('map',base)]) if metric!=3 else Pipeline([('map',base)])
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
        if kind<=3:np.testing.assert_array_equal(graph.get_feature_names_out(),['tsne0','tsne1'])
        parts.append(z);expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(out/(label+'_source.txt'),expected)
        current['source_warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        result=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True);output=result.stdout+result.stderr;(out/(label+'_actual.txt')).write_text(output)
        if result.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
        actual=np.fromstring(output,sep=' ')
        if actual.shape!=expected.shape:report['failures'].append(dict(case=number,reason='output width'));save();continue
        current['max_difference']=float(np.max(abs(actual-expected)))
        if not np.allclose(actual,expected,rtol=3e-8,atol=3e-8):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_difference']))
        save()
    assert get_tags(TSNE(metric='precomputed')).input_tags.pairwise
    valid=lambda:TSNE(perplexity=3,init='random',random_state=0,learning_rate=.1,max_iter=300,min_grad_norm=1e10)
    source_guards={
        'intermediate':lambda:Pipeline([('map',valid()),('scale',StandardScaler())]).fit(x),
        'weights':lambda:Pipeline([('map',valid())]).fit_transform(x,map__sample_weight=np.ones(18)),
        'union':lambda:FeatureUnion([('map',valid())]).fit_transform(x),
        'rate_negative':lambda:TSNE(learning_rate=-1,perplexity=3).fit(x),
        'csr_pca':lambda:TSNE(init='pca',perplexity=3).fit(sp.csr_matrix(x)),
        'array_shape':lambda:TSNE(init=np.zeros((18,3)),perplexity=3).fit(x),
        'transform':lambda:Pipeline([('map',valid())]).fit(x).transform(x),
        'names_unfitted':lambda:valid().get_feature_names_out(),
    }
    for name,action in source_guards.items():
        try:action()
        except (ValueError,TypeError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
        else:raise AssertionError('Source accepted '+name)
    report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(cases)} t-SNE composition cases, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
