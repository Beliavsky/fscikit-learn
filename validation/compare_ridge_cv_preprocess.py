"""Larger RidgeCV public fits around contiguous-reduction boundaries."""
import itertools
import compare_ridge_cv_evr as raw

def fixtures():
 for (n,p),seed,intercept,weights,storage,gcv,scenario in itertools.product([(8,1),(9,3),(9,17),(129,3)],[0,42],range(2),[0,1],[0,2,4],[1,2],['normal','offset']):
  yield dict(n=n,p=p,m=3,seed=seed,intercept=intercept,weights=weights,scoring=0,scenario=scenario,storage=storage,gcv=gcv)

if __name__=='__main__':
 raw.fixtures=fixtures
 raw.main()
