"""Dense SVD RidgeCV fits spanning NumPy target/error reduction boundaries."""
import itertools
import compare_ridge_cv_economy as raw

def fixtures():
 shapes=[(8,1),(9,3),(17,3),(127,3),(128,3),(129,1),(129,3),(257,3),(9,17)]
 for (n,p),seed,intercept,weights,scoring,scenario in itertools.product(shapes,[0,42],range(2),range(3),[0,2],['normal','offset']):
  yield dict(n=n,p=p,m=3,seed=seed,intercept=intercept,weights=weights,scoring=scoring,scenario=scenario)

if __name__=='__main__':
 raw.fixtures=fixtures
 raw.main()
