"""Pinned isotonic columns, signed fitting weights and weighted scores."""
from pathlib import Path
import copy,hashlib,io,itertools,json,warnings
import numpy as np,sklearn,scipy
from sklearn.isotonic import IsotonicRegression
OUT=Path(__file__).resolve().parents[1]/'validation/results/isotonic_columns'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);accepted=[];rejected=[];total=0;nan_count=0
 for inc,xrank,yrank,fitmode,scoremode,bounds,query,workflow in itertools.product(range(3),[1,2],[1,2],range(4),range(4),range(3),range(2),range(2)):
  total+=1;x=np.array([0.,1.,1.,2.,3.,4.,5.,6.]);y=np.array([0.,4.,2.,1.,5.,3.,8.,7.]);fw=np.array([1.,.3,2.,1.,.4,2.,.7,1.])
  if fitmode==1:fw[[1,3]]=0
  if fitmode==2:fw[[1,3]]=-2
  if fitmode==3:fw[:]=0;fw[3]=1
  q=np.array([0.,.5,1.,2.3,4.,5.5,6.]);truth=np.array([0.,1.,2.,2.,4.,7.,9.]);sw=np.array([1.,.3,2.,0.,1.,.6,2.])
  if query:q[[0,-1]]=[-1.,7.]
  if scoremode==1:sw[1]=-.5
  if scoremode==2:sw=-sw
  if scoremode==3:sw[:]=0
  m=IsotonicRegression(increasing=[True,False,'auto'][inc],out_of_bounds=['nan','clip','raise'][bounds]);xx=x if xrank==1 else x[:,None];qq=q if xrank==1 else q[:,None]
  response=io.StringIO()
  def emit(a,s=response):s.write(str(np.size(a))+'\n'+' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if workflow:trained=m.fit_transform(xx,y,**({} if fitmode==0 else dict(sample_weight=fw)))
   else:m.fit(xx,y,**({} if fitmode==0 else dict(sample_weight=fw)));trained=m.predict(xx)
   emit(m.X_thresholds_);emit(m.y_thresholds_);emit([m.X_min_,m.X_max_,int(m.increasing_)]);emit(trained)
   assert list(m.get_feature_names_out())==['isotonicregression0'] and list(m.get_feature_names_out(['wrong','number','ignored']))==['isotonicregression0']
   stage='prediction';error=None;predok=scoreok=0
   try:
    prediction=m.predict(qq);predok=1;emit(prediction);nan_count+=int(np.isnan(prediction).sum());stage='score'
    score=m.score(qq,truth if yrank==1 else truth[:,None],**({} if scoremode==0 else dict(sample_weight=sw)));scoreok=1;emit([score])
   except (ValueError,ZeroDivisionError) as exc:error=type(exc).__name__+': '+str(exc)
   if error is None:
    owned=copy.deepcopy(m);m.fit(x+100,y);emit(owned.predict(np.array([0.,1.,3.,6.])) )
  entry=io.StringIO();entry.write(' '.join(map(str,[inc,xrank,yrank,fitmode,scoremode,bounds,query,workflow,predok,scoreok]))+'\n')
  for a in [x,y,fw,q,truth,sw]:entry.write(' '.join(format(float(v),'.17g') for v in a)+'\n')
  entry.write(response.getvalue())
  if error is None:accepted.append(entry.getvalue())
  else:
   path=OUT/f'rejected_{total}.txt';path.write_text('1\n'+entry.getvalue());expected='outside fitted bounds' if stage=='prediction' else ('targets must be finite' if np.any(~np.isfinite(prediction)) else 'weights sum to zero')
   rejected.append(dict(case=total,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stage=stage,message=error,expected=expected))
 guards=[]
 for mode in ['all_negative','all_zero','fit_width','predict_width','score_width','unfitted_names']:
  m=IsotonicRegression();x=np.arange(4.);y=x.copy()
  try:
   if mode=='all_negative':m.fit(x,y,sample_weight=-np.ones(4))
   elif mode=='all_zero':m.fit(x,y,sample_weight=np.zeros(4))
   elif mode=='fit_width':m.fit(np.ones((4,2)),y)
   elif mode=='predict_width':m.fit(x,y).predict(np.ones((4,2)))
   elif mode=='score_width':m.fit(x,y).score(x,np.ones((4,2)))
   else:m.get_feature_names_out()
  except (ValueError,AttributeError) as exc:guards.append(dict(mode=mode,message=str(exc)))
  else:raise AssertionError(mode)
 (OUT/'reference.txt').write_text(str(len(accepted))+'\n'+''.join(accepted));summary=dict(configurations=total,accepted=len(accepted),rejected=rejected,guards=guards,prediction_nan_values=nan_count,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
if __name__=='__main__':
 r=oracle();print(r['configurations'],r['accepted'],len(r['rejected']),len(r['guards']))
