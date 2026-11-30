program test_matrix_search
 use sklearn,only:dp,ridge,kernel_ridge,grid_search_cv,randomized_search_cv,param,parameter_value,parameter_set, &
  multi_output_classifier,multi_output_regressor,gaussian_nb,matrix_search_prediction
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error
 implicit none
 type(grid_search_cv)::search,copied,paired,wrapped,classifier,hooked
 type(randomized_search_cv)::random1,random2
 type(ridge)::model,manual
 type(kernel_ridge)::kernel
 type(multi_output_classifier)::moc
 type(multi_output_regressor)::mor
 type(gaussian_nb)::nb
 type(matrix_search_prediction)::prob
 type(parameter_value)::value
 real(dp)::x(30,3),y(30,2),weights(30),gram(30,30),score
 real(dp),allocatable::prediction(:,:)
 integer::i,j,c,labels(30,2),fit_calls=0,score_calls=0,set_calls=0,response_calls=0
 integer,allocatable::ids(:),classes(:,:)
 do i=1,30
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
  labels(i,:)=[mod(i,2),mod(i/2,2)]
 end do
 y(:,1)=2*x(:,1)+x(:,2);y(:,2)=x(:,1)-x(:,3)
 weights=1;weights(:2)=0;model%alpha=.3_dp
 allocate(search%estimator,source=model)
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='alpha';search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.3_dp),param(1._dp)]
 search%param_grid(1)%axes(2)%name='fit_intercept';search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
 search%cv=3;search%return_train_score=.true.;search%scoring='neg_mean_squared_error'
 call search%fit(x,y,weights)
 call require(size(search%cv_results_%params)==6,'matrix Cartesian candidate count')
 call require(.not.allocated(model%coef_matrix_),'matrix search preserves caller model')
 do c=1,6
  manual=model;value=search%cv_results_%params(c)%get('alpha');manual%alpha=value%as_real()
  value=search%cv_results_%params(c)%get('fit_intercept');manual%fit_intercept=value%as_logical()
  do i=1,3
   ids=search%folds_(i)%train;call manual%fit(x(ids,:),y(ids,:),weights(ids))
   score=-mean_squared_error(y(search%folds_(i)%test,:),manual%predict_matrix(x(search%folds_(i)%test,:)))
   call require(abs(score-search%cv_results_%split_test_score(c,i,1))<1.e-14_dp,'matrix fold/parameter fits agree')
  end do
 end do
 prediction=search%predict_matrix(x)
 score=-mean_squared_error(y,prediction)
 call require(abs(score-search%score(x,y))<1.e-14_dp,'refitted matrix search score delegates selected scorer')
 copied=search;search%refit=.false.;call search%fit(x,y)
 call require(.not.allocated(search%best_estimator_).and.search%best_index_>0,'matrix non-refit selection metadata')
 call require(all(copied%predict_matrix(x)==prediction),'copied fitted matrix search owns state')
 allocate(paired%estimator,source=kernel);select type(m=>paired%estimator)
 type is(kernel_ridge);m%kernel='precomputed'
 end select
 paired%param_grid=copied%param_grid
 paired%param_grid(1)%axes=paired%param_grid(1)%axes(:1)
 paired%cv=3;paired%scoring='neg_mean_squared_error';gram=matmul(x,transpose(x))
 call paired%fit(gram,y,weights)
 do c=1,3
  manual=model;manual%fit_intercept=.false.
  value=paired%cv_results_%params(c)%get('alpha');manual%alpha=value%as_real()
  do i=1,3
   ids=paired%folds_(i)%train;call manual%fit(x(ids,:),y(ids,:),weights(ids))
   score=-mean_squared_error(y(paired%folds_(i)%test,:),manual%predict_matrix(x(paired%folds_(i)%test,:)))
   call require(abs(score-paired%cv_results_%split_test_score(c,i,1))<1.e-12_dp,'matrix search pairwise axes')
  end do
 end do
 allocate(wrapped%estimator,source=mor);allocate(wrapped%matrix_base_estimator,source=model)
 wrapped%param_grid=copied%param_grid
 wrapped%param_grid(1)%axes(1)%name='estimator__alpha'
 wrapped%param_grid(1)%axes(2)%name='estimator__fit_intercept'
 wrapped%cv=3;wrapped%scoring='neg_mean_squared_error'
 call wrapped%fit(x,y,weights)
 call require(maxval(abs(wrapped%cv_results_%mean_test_score-copied%cv_results_%mean_test_score))<1.e-12_dp, &
  'multiple nested matrix base parameters applied to fresh candidates')
 allocate(classifier%estimator,source=moc);allocate(classifier%matrix_base_estimator,source=nb)
 allocate(classifier%param_grid(1));allocate(classifier%param_grid(1)%axes(1))
 classifier%param_grid(1)%axes(1)%name='estimator__var_smoothing'
 classifier%param_grid(1)%axes(1)%values=[param(.01_dp)]
 classifier%cv=3;classifier%scoring='accuracy'
 call classifier%fit(x,labels==1)
 classes=classifier%predict_class_matrix(x);prediction=classifier%predict_matrix(x)
 call require(all(classes==int(prediction)),'matrix class prediction adapter')
 prob=classifier%matrix_response(x,'predict_proba')
 call require(size(prob%outputs)==2,'refitted matrix probability lists')
 call require(size(prob%classes)==2.and.all(prob%classes(1)%values==[0,1]),'fitted per-output response classes')
 do j=1,2
  call require(all(abs(sum(prob%outputs(j)%values,dim=2)-1)<1.e-14_dp),'probability rows sum to one')
 end do
 allocate(hooked%estimator,source=model);hooked%param_grid=paired%param_grid
 hooked%param_grid(1)%axes(1)%name='custom_alpha';hooked%scoring='neg_mean_squared_error'
 hooked%cv=3;hooked%return_train_score=.true.
 hooked%set_params_func=>set_hook;hooked%matrix_fit_func=>fit_hook;hooked%matrix_scorer_func=>score_hook
 call hooked%fit(x,y,weights)
 call require(fit_calls==10.and.set_calls==10.and.score_calls==18,'matrix search callback dispatch counts')
 hooked%matrix_response_func=>response_hook
 prediction=hooked%predict_matrix(x)
 manual=model;value=hooked%best_params_%get('custom_alpha');manual%alpha=value%as_real()
 call manual%fit(x,y,weights)
 call require(response_calls==1.and.all(prediction==manual%predict_matrix(x)),'matrix search response callback')
 random1%estimator=model;random1%param_grid=copied%param_grid;random1%scoring='neg_mean_squared_error'
 random1%cv=3;random1%n_iter=3;random1%random_state=42;random2=random1
 call random1%fit(x,y);call random2%fit(x,y)
 call require(all(random1%cv_results_%mean_test_score==random2%cv_results_%mean_test_score),'seeded matrix search repeat')
 call copied%fit(x,y(:,1))
 call require(size(copied%predict(x))==30,'vector fit resets matrix target mode')
 print *,'matrix parameter search tests passed'
contains
 function response_hook(estimator,features,method) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  character(*),intent(in)::method
  type(matrix_search_prediction)::value
  response_calls=response_calls+1
  call require(method=='predict','custom matrix search prediction method')
  select type(estimator)
  type is(ridge);value%values=estimator%predict_matrix(features)
  class default;call require(.false.,'unexpected matrix search response type')
  end select
 end function
 subroutine set_hook(estimator,parameters)
  class(*),intent(inout)::estimator
  type(parameter_set),intent(in)::parameters
  set_calls=set_calls+1
  select type(estimator)
  type is(ridge);estimator%alpha=parameters%items(1)%value%as_real()
  class default;call require(.false.,'unexpected matrix search parameter type')
  end select
 end subroutine
 subroutine fit_hook(estimator,features,targets,sample_weight)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  fit_calls=fit_calls+1
  call require(present(sample_weight),'matrix search callback receives fit weights')
  call require(size(sample_weight)==size(features,1),'matrix search callback receives sliced weights')
  select type(estimator)
  type is(ridge);call estimator%fit(features,targets,sample_weight)
  class default;call require(.false.,'unexpected matrix search fit type')
  end select
 end subroutine
 real(dp) function score_hook(estimator,features,targets,name,scoring) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  character(*),intent(in)::name,scoring
  score_calls=score_calls+1
  call require(len_trim(name)>0.and.scoring=='neg_mean_squared_error','matrix search scorer metadata')
  select type(estimator)
  type is(ridge);value=-mean_squared_error(targets,estimator%predict_matrix(features))
  class default;call require(.false.,'unexpected matrix search score type')
  end select
 end function
end program
