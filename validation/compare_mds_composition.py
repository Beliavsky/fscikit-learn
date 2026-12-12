"""Source MDS terminal Pipeline and custom-scored grid-search contracts."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,scipy.sparse as sp
import sklearn
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import euclidean_distances
from sklearn.utils import get_tags
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def terminal(estimator):
    while isinstance(estimator,Pipeline):estimator=estimator.steps[-1][1]
    return estimator

def score(estimator,x,y=None):return -terminal(estimator).stress_

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True);assert sklearn.__version__=='1.6.1'
    paths={inspect.getsourcefile(o) for o in [MDS,StandardScaler,Pipeline,FeatureUnion,ColumnTransformer,GridSearchCV]}
    report=dict(status='running',source_version=sklearn.__version__,source_hashes={p:sha(p) for p in paths},cases=[],failures=[],source_guards=[])
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    x=np.array([[np.sin(.31*i)+.1*i,np.cos(.17*i),np.sin(.53*i)] for i in range(1,19)]);y=np.arange(1,19)
    configurations=[]
    for kind in range(1,8):
        for metric,normalized in [(1,0),(1,1),(0,0),(0,1),(0,2)]:
            for seed in [0,42]:
                for target in ([0] if kind<=3 else [0,1]):configurations.append((kind,metric,normalized,seed,target))
    for number,(kind,metric,normalized,seed,target) in enumerate(configurations,1):
        label=f'case_{number:03}';request=f'{kind} {metric} {normalized} {seed} {target}\n';path=out/(label+'_input.txt');path.write_text(request)
        current=dict(case=number,kind=kind,metric=bool(metric),normalized=normalized,seed=seed,target=bool(target),input_sha256=sha(path));report['cases'].append(current)
        base=MDS(n_init=1,max_iter=5,random_state=seed,metric=bool(metric),normalized_stress=['auto',False,True][normalized])
        data=x
        if kind in [6,7]:base.set_params(dissimilarity='precomputed');data=euclidean_distances(x)
        if kind==7:graph=Pipeline([('map',base)])
        else:graph=Pipeline([('scale',StandardScaler()),('map',base)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if kind==1:
                graph.fit(data,y);model=terminal(graph);z=model.embedding_;parts=[np.array([model.stress_,model.n_iter_,model.n_features_in_])]
            elif kind==2:
                z=graph.fit_transform(data,y);model=terminal(graph);parts=[np.array([model.stress_,model.n_iter_,model.n_features_in_])]
            elif kind==3:
                outer=Pipeline([('nested',graph)]);z=outer.fit_transform(data);parts=[np.array([terminal(outer).stress_])]
            else:
                estimator=base if kind in [4,6] else graph;prefix='map__' if kind in [5,7] else ''
                search=GridSearchCV(estimator,{prefix+'max_iter':[3,7],prefix+'n_components':[1,2]},cv=3,scoring=score).fit(data,y if target else None)
                parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],np.array([search.best_index_,search.best_score_,terminal(search.best_estimator_).stress_])]
                z=terminal(search.best_estimator_).embedding_
        parts.append(z@z.T);expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(out/(label+'_source.txt'),expected)
        current['source_warnings']=len(caught)
        run=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True);output=run.stdout+run.stderr;(out/(label+'_actual.txt')).write_text(output)
        if run.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
        actual=np.fromstring(output,sep=' ')
        if actual.shape!=expected.shape:report['failures'].append(dict(case=number,reason='output shape'));save();continue
        current['max_difference']=float(np.max(abs(actual-expected)))
        if not np.allclose(actual,expected,rtol=3e-8,atol=3e-8):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_difference']))
        save()
    assert get_tags(MDS(dissimilarity='precomputed')).input_tags.pairwise
    source_cases={
        'intermediate':lambda:Pipeline([('map',MDS(n_init=1,max_iter=1)),('scale',StandardScaler())]).fit(x),
        'weights':lambda:Pipeline([('map',MDS(n_init=1,max_iter=1))]).fit_transform(x,map__sample_weight=np.ones(18)),
        'csr':lambda:Pipeline([('scale',StandardScaler(with_mean=False)),('map',MDS(n_init=1,max_iter=1))]).fit(sp.csr_matrix(x)),
        'union':lambda:FeatureUnion([('map',MDS())]).fit_transform(x),
        'column':lambda:ColumnTransformer([('map',MDS(),[0,1,2])]).fit_transform(x),
        'normalized_text':lambda:MDS(normalized_stress='false',n_init=1,max_iter=1).fit(x),
        'transform':lambda:Pipeline([('map',MDS(n_init=1,max_iter=1))]).fit(x).transform(x),
        'names':lambda:Pipeline([('map',MDS(n_init=1,max_iter=1))]).fit(x).get_feature_names_out(),
    }
    for name,action in source_cases.items():
        try:action()
        except (ValueError,TypeError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
        else:raise AssertionError('Source accepted '+name)
    report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(report['cases'])} MDS composition/search cases, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
