"""Invalid no-target fits, missing methods and refit/frozen behavior."""
from pathlib import Path
import argparse,json,subprocess,warnings
import numpy as np
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV
from sklearn.decomposition import PCA,FactorAnalysis,LatentDirichletAllocation,NMF
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.frozen import FrozenEstimator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    x=np.array([[1.2+np.sin(i),1.2+np.cos(.7*i),1.2+np.sin(.37*i),1.2+np.cos(.21*i)]for i in range(1,37)]);checks=[]
    jobs=[(m,0)for m in list(range(15))+list(range(16,23))]+[(9,f)for f in (1,2,3)]
    for mode,family in jobs:
        base=PCA(n_components=2,svd_solver='full');grid={'n_components':[1,2]};kwargs=dict(cv=2,error_score='raise')
        factory=[GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV][family]
        if family==1:kwargs.update(n_iter=2,random_state=0)
        if family>=2:kwargs.update(factor=2,min_resources=18,max_resources=36,random_state=0)
        if mode==0:base=NMF(n_components=2,max_iter=1,init='random',random_state=0)
        if mode==7:base=LogisticRegression();grid={}
        if mode==9:base.fit(x);base=FrozenEstimator(base);grid={}
        if mode==10:base=LatentDirichletAllocation(n_components=2,max_iter=1,random_state=0)
        if mode==11:base=NMF(n_components=2,max_iter=1,init='random',random_state=0);kwargs['scoring']=lambda e,a,y=None:-float(np.sum(e.transform(a)**2))
        if mode==8:kwargs['scoring']='neg_mean_squared_error'
        if mode in(3,16,17,18):kwargs['refit']=False
        search=factory(base,grid,**kwargs)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if mode==1:Pipeline([('nmf',NMF(n_components=2,max_iter=1,init='random'))]).fit(x).score(x)
                elif mode==2:Pipeline([('lda',LatentDirichletAllocation(n_components=2,max_iter=1))]).fit(x).score_samples(x)
                elif mode in(3,16,17,18):
                    search.fit(x)
                    if mode==3:search.score(x)
                    if mode==16:search.transform(x)
                    if mode==17:search.inverse_transform(x[:,:2])
                    if mode==18:search.score_samples(x)
                elif mode==4:search.score(x)
                elif mode==5:search.fit(x).predict(x)
                elif mode==6:search.fit(x,sample_weight=np.ones(36))
                elif mode==10:search.fit(x).inverse_transform(x[:,:2])
                elif mode==11:search.fit(x).score_samples(x)
                elif mode==12:Pipeline([('pca',base)]).fit(x).score(x,np.ones(36),sample_weight=np.ones(36))
                elif mode==13:FrozenEstimator(FactorAnalysis(n_components=2,max_iter=1).fit(x)).score(x,np.ones(36),sample_weight=np.ones(36))
                elif mode==14:search.fit(x,np.array([0.]))
                elif mode==19:search.transform(x)
                elif mode==20:search.score_samples(x)
                elif mode==21:Pipeline([('keep','passthrough')]).fit(x).score(x)
                elif mode==22:FrozenEstimator(base).score(x)
                else:search.fit(x)
            rejected=False;error=None
        except (ValueError,AttributeError,TypeError)as exc:rejected=True;error=type(exc).__name__
        p=subprocess.run([str(args.executable),str(mode),str(family)],capture_output=True,text=True)
        passed=rejected and p.returncode!=0 and 'unexpected accepted'not in p.stdout
        checks.append(dict(mode=mode,family=family,passed=passed,source_rejected=rejected,source_error=error,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    args.report.write_text(json.dumps(dict(checks=checks),indent=2)+'\n');assert all(c['passed']for c in checks),checks
    print('Target-free guards:',len(checks),'passed')


if __name__=='__main__':main()
