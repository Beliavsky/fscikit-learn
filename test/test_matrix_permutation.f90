program test_matrix_permutation
 use sklearn,only:dp,ridge,random_forest_regressor,multi_output_classifier,gaussian_nb,cross_validation_options, &
  cross_validate,cross_validation_result,permutation_test_score,permutation_score_result
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error
 implicit none
 type::counter_estimator
  integer::fits=0
 end type
 type(counter_estimator)::counter
 type(ridge)::model
 type(random_forest_regressor)::forest,manual_forest
 type(multi_output_classifier)::classifier
 type(gaussian_nb)::nb
 type(cross_validation_options)::options,classification,callbacks
 type(cross_validation_result)::cv
 type(permutation_score_result)::global,all_group,singleton,integer_result,logical_result,warm_result,custom
 real(dp)::x(30,3),y(30,2),weights(30),paired(30,2),expected,fold_scores(3)
 integer::i,labels(30,2),groups(30),one_group(30),single_groups(30),fit_calls=0,score_calls=0
 integer,allocatable::ids(:)
 do i=1,30
  x(i,:)=[real(i,dp),sin(real(i,dp)),cos(real(i,dp))]
  labels(i,:)=[mod(i,2),mod(i/2,2)];groups(i)=mod(i,4)*7-10;single_groups(i)=i-17
 end do
 y(:,1)=.2_dp*x(:,1)+x(:,2);y(:,2)=.1_dp*x(:,1)-x(:,3)
 weights=1;weights(:2)=0;one_group=9;model%alpha=.3_dp
 options%cv=3;options%scoring='neg_mean_squared_error';options%return_indices=.true.
 cv=cross_validate(model,x,y,options,weights)
 global=permutation_test_score(model,x,y,options,4,42,sample_weight=weights)
 expected=sum(cv%test_score(:,1))/3
 call require(abs(global%score-expected)<1.e-14_dp,'matrix permutation observed score matches independent folds')
 call require(.not.allocated(model%coef_matrix_),'matrix permutation preserves caller prototype')
 all_group=permutation_test_score(model,x,y,options,4,42,one_group,weights)
 call require(all(global%permutation_scores==all_group%permutation_scores),'one group equals global row shuffling')
 singleton=permutation_test_score(model,x,y,options,4,42,single_groups,weights)
 call require(all(singleton%permutation_scores==singleton%score).and.singleton%pvalue==1, &
  'singleton groups retain targets and count ties')
 expected=real(count(global%permutation_scores>=global%score)+1,dp)/5
 call require(global%pvalue==expected,'matrix permutation p-value includes observed correction')
 classification%cv=3;classification%scoring='f1_samples'
 allocate(classification%matrix_base_estimator,source=nb)
 integer_result=permutation_test_score(classifier,x,labels,classification,3,2026,groups)
 logical_result=permutation_test_score(classifier,x,labels==1,classification,3,2026,groups)
 call require(integer_result%score==logical_result%score.and. &
  all(integer_result%permutation_scores==logical_result%permutation_scores),'logical/int matrix permutation bindings')
 forest%n_estimators=5;forest%max_depth=3;forest%random_state=42;forest%warm_start=.true.
 call forest%set_max_features(3);manual_forest=forest
 do i=1,3
  ids=cv%indices(i)%train;call manual_forest%fit(x(ids,:),y(ids,:),weights(ids))
  fold_scores(i)=-mean_squared_error(y(cv%indices(i)%test,:),manual_forest%predict_multi(x(cv%indices(i)%test,:)))
 end do
 warm_result=permutation_test_score(forest,x,y,options,2,42,sample_weight=weights)
 call require(abs(warm_result%score-sum(fold_scores)/3)<1.e-14_dp,'permutation reuses warm model across folds')
 call require(.not.allocated(forest%estimators_),'permutation does not fit caller warm forest')
 paired(:,1)=x(:,1);paired(:,2)=17+5*x(:,1);weights=x(:,1)
 callbacks%cv=3;callbacks%task='regression';callbacks%matrix_fit_func=>counter_fit
 callbacks%matrix_scorer_func=>counter_score
 custom=permutation_test_score(counter,x,paired,callbacks,4,42,groups,weights)
 call require(counter%fits==0.and.fit_calls==15.and.score_calls==15,'matrix callback fit/score lifecycle')
 call require(custom%score==2.and.all(custom%permutation_scores==2),'clone each permutation, reuse each fold model')
 call require(custom%pvalue==1,'callback score ties counted')
 print *,'matrix permutation significance tests passed'
contains
 subroutine counter_fit(estimator,features,targets,sample_weight)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  fit_calls=fit_calls+1
  call require(all(targets(:,2)==17+5*targets(:,1)),'target columns stay paired during row permutation')
  call require(present(sample_weight),'permutation callback receives fit weights')
  call require(all(sample_weight==features(:,1)),'fit weights follow original feature rows')
  select type(estimator)
  type is(counter_estimator);estimator%fits=estimator%fits+1
  class default;call require(.false.,'unexpected permutation callback estimator')
  end select
 end subroutine
 real(dp) function counter_score(estimator,features,targets,name,scoring) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  character(*),intent(in)::name,scoring
  score_calls=score_calls+1
  select type(estimator)
  type is(counter_estimator);value=real(estimator%fits,dp)
  class default;call require(.false.,'unexpected permutation score estimator')
  end select
 end function
end program
