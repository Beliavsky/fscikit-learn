program test_mutable_search_scoring
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:ridge
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv,search_scorer
 use sklearn_parameter_space,only:param
 implicit none
 type(iterative_imputer)::imputer
 type(ridge)::r
 type(pipeline)::graph
 type(grid_search_cv)::search,copy
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::a(:),b(:)
 real(dp)::value
 integer::i,j
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=.true.;imputer%random_state=42
 r%alpha=.5_dp;r%solver='lsqr';r%tol=1.e-12_dp
 allocate(graph%steps(2));graph%steps(1)%name='impute';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=imputer);allocate(graph%steps(2)%model,source=r)
 allocate(search%estimator,source=graph);search%cv=3;search%return_train_score=.true.
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='impute__max_iter';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 allocate(search%scorers(2));search%scorers(1)%name='mse';search%scorers(1)%scoring='neg_mean_squared_error'
 search%scorers(2)%name='rmse';search%scorers(2)%scoring='neg_root_mean_squared_error';search%refit_metric='mse'
 call search%fit(x,y)
 call require(maxval(abs(search%cv_results_%split_test_score(:,:,2)+sqrt(-search%cv_results_%split_test_score(:,:,1))))<1.e-12_dp,'multimetric scores share one prediction response')
 call require(maxval(abs(search%cv_results_%split_train_score(:,:,2)+sqrt(-search%cv_results_%split_train_score(:,:,1))))<1.e-12_dp,'train group has an independent response cache')
 copy=search;a=search%predict_mutable(x(:7,:));b=copy%predict_mutable(x(:7,:))
 call require(all(a==b),'copied search owns fitted posterior RNG')
 value=search%score_mutable(x(:7,:),y(:7));a=search%predict_mutable(x(:7,:));b=copy%predict_mutable(x(:7,:))
 call require(maxval(abs(a-b))>1.e-8_dp,'best score mutates the owned posterior estimator')
 print *,'mutable CV scoring, shared responses and owned best-estimator state passed'
end program
