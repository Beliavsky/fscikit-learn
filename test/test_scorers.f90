program test_scorers
 use sklearn_scorers,only:named_scorer,get_scorer,get_scorer_names
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv,param
 use sklearn_validation,only:cross_validate,cross_validation_options,cross_validation_result
 use sklearn_metrics,only:median_absolute_error,explained_variance_score
 use sklearn_naive_bayes,only:gaussian_nb
 implicit none
 type(named_scorer)::scorer,copied
 type(ridge)::model
 type(grid_search_cv)::search
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(gaussian_nb)::classifier
 character(64),allocatable::names(:)
 real(dp)::x(18,2),y(18),w(18),value
 real(dp),allocatable::p(:)
 integer::i,labels(18)
 do i=1,18
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
 end do
 y=2+x(:,1)+x(:,2);w=1;w(:3)=0
 call model%fit(x,y)
 p=model%predict(x)
 names=get_scorer_names()
 call require(size(names)==56,'56 bound sklearn scorer names')
 do i=2,size(names)
  call require(names(i)>names(i-1),'scorer registry is sorted and unique')
 end do
 scorer=get_scorer('neg_median_absolute_error');copied=scorer
 value=scorer%score(model,x,y,w)
 call require(abs(value+median_absolute_error(y,p,sample_weight=w))<1.e-14_dp,'weighted loss sign')
 scorer=get_scorer('explained_variance')
 call require(copied%name()=='neg_median_absolute_error','scorer factory returns independent owned values')
 call require(abs(scorer%score(model,x,y)-explained_variance_score(y,p))<1.e-14_dp,'variance scorer')
 options%cv=3;options%scoring='neg_median_absolute_error';options%return_estimator=.true.
 options%return_indices=.true.
 cv=cross_validate(model,x,y,options)
 do i=1,3
  value=copied%score(cv%estimators(i)%model,x(cv%indices(i)%test,:),y(cv%indices(i)%test))
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'CV uses common named scorer dispatch')
 end do
 allocate(search%estimator,source=model);allocate(search%param_grid(1))
 allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='alpha'
 search%param_grid(1)%axes(1)%values=[param(0._dp),param(1._dp),param(20._dp)]
 search%cv=3;search%scoring='explained_variance';call search%fit(x,y)
 call require(search%best_index_==1,'new named scorer selects best grid candidate')
 labels=mod([(i,i=1,18)],3)
 call classifier%fit(x,labels)
 scorer=get_scorer('roc_auc_ovr')
 options%scoring='roc_auc_ovr';options%cv=3
 cv=cross_validate(classifier,x,labels,options)
 do i=1,3
  value=scorer%score(cv%estimators(i)%model,x(cv%indices(i)%test,:),labels(cv%indices(i)%test))
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'multiclass named ROC AUC in CV')
 end do
 print *,'named scorer tests passed'
end program
