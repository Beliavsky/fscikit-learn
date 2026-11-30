program test_matrix_curves
 use sklearn,only:dp,ridge,kernel_ridge,learning_curve,validation_curve,learning_curve_options, &
  learning_curve_result,validation_curve_result,cross_validation_options,parameter_value,param,parameter_set
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error
 implicit none
 type(ridge)::model,manual
 type(kernel_ridge)::kernel
 type(learning_curve_options)::options,paired_options
 type(learning_curve_result)::curve,paired,hooked
 type(validation_curve_result)::validation,custom_validation
 type(cross_validation_options)::base
 type(parameter_value)::values(3)
 real(dp)::x(30,3),y(30,2),weights(30),gram(30,30),score
 integer::i,j,nt,fit_calls=0,score_calls=0,partial_calls=0,init_calls=0
 integer,allocatable::ids(:)
 do i=1,30
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=2*x(:,1)+x(:,2);y(:,2)=x(:,1)-x(:,3)
 weights=1;weights(:2)=0;model%alpha=.3_dp
 options%cv=3;options%scoring='neg_mean_squared_error';options%train_sizes=[1._dp,.5_dp,.5_dp,.8_dp]
 options%shuffle=.true.;options%random_state=42;options%return_times=.true.
 curve=learning_curve(model,x,y,options,weights)
 call require(all(curve%train_sizes==[10,16,20]),'matrix curve sorts/deduplicates training fractions')
 call require(.not.allocated(model%coef_matrix_),'matrix curve leaves caller unfitted')
 do i=1,3
  do j=1,3
   nt=curve%train_sizes(j);ids=curve%folds(i)%train(:nt)
   manual=model;call manual%fit(x(ids,:),y(ids,:),weights(ids))
   score=-mean_squared_error(y(curve%folds(i)%test,:),manual%predict_matrix(x(curve%folds(i)%test,:)))
   call require(abs(score-curve%test_score(j,i))<1.e-14_dp,'weighted shuffled prefix agrees with manual fit')
  end do
 end do
 call require(all(curve%fit_time>=0).and.all(curve%score_time>=0),'matrix curve timings nonnegative')
 paired_options=options;model%fit_intercept=.false.;kernel%alpha=model%alpha;kernel%kernel='precomputed'
 gram=matmul(x,transpose(x));curve=learning_curve(model,x,y,options,weights)
 paired=learning_curve(kernel,gram,y,paired_options,weights)
 call require(maxval(abs(curve%test_score-paired%test_score))<1.e-12_dp,'prefix pairwise test/train column slicing')
 values=[param(.1_dp),param(.3_dp),param(1._dp)]
 base=options%cross_validation_options
 validation=validation_curve(model,x,y,'alpha',values,base,weights)
 do i=1,3
  ids=validation%folds(i)%train
  do j=1,3
   manual=model;manual%alpha=values(j)%as_real();call manual%fit(x(ids,:),y(ids,:),weights(ids))
   score=-mean_squared_error(y(validation%folds(i)%test,:),manual%predict_matrix(x(validation%folds(i)%test,:)))
   call require(abs(score-validation%test_score(j,i))<1.e-14_dp,'matrix validation parameters applied per clone')
  end do
 end do
 options%matrix_fit_func=>fit_hook;options%matrix_scorer_func=>score_hook
 hooked=learning_curve(model,x,y,options,weights)
 call require(fit_calls==9.and.score_calls==18,'matrix learning callbacks run for each prefix and score')
 call require(all(hooked%test_score==curve%test_score),'matrix learning fit/score callbacks preserve values')
 options%exploit_incremental_learning=.true.;options%matrix_partial_fit_func=>partial_hook
 options%incremental_init_func=>init_hook
 hooked=learning_curve(model,x,y,options,weights)
 call require(partial_calls==9.and.init_calls==3,'incremental matrix callbacks and per-fold initialization')
 custom_validation=validation_curve(model,x,y,'custom_alpha',values,base,weights,set_hook)
 call require(all(custom_validation%test_score==validation%test_score),'custom matrix parameter callback values')
 print *,'matrix learning/validation curve tests passed'
contains
 subroutine fit_hook(estimator,features,targets,sample_weight)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  fit_calls=fit_calls+1
  select type(estimator)
  type is(ridge);call estimator%fit(features,targets,sample_weight)
  class default;call require(.false.,'unexpected curve fit type')
  end select
 end subroutine
 real(dp) function score_hook(estimator,features,targets,name,scoring) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  character(*),intent(in)::name,scoring
  score_calls=score_calls+1
  call require(len_trim(name)>0.and.scoring=='neg_mean_squared_error','curve scorer metadata')
  select type(estimator)
  type is(ridge);value=-mean_squared_error(targets,estimator%predict_matrix(features))
  class default;call require(.false.,'unexpected curve score type')
  end select
 end function
 subroutine partial_hook(estimator,features,targets,classes,sample_weight)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  integer,optional,intent(in)::classes(:)
  real(dp),optional,intent(in)::sample_weight(:)
  partial_calls=partial_calls+1
  call require(.not.present(classes),'regression incremental classes absent')
  call require(present(sample_weight),'incremental fit weights forwarded')
  call require(size(sample_weight)==30,'Source incremental weights remain unsliced')
  call fit_hook(estimator,features,targets)
 end subroutine
 subroutine init_hook(estimator)
  class(*),intent(inout)::estimator
  init_calls=init_calls+1
 end subroutine
 subroutine set_hook(estimator,parameters)
  class(*),intent(inout)::estimator
  type(parameter_set),intent(in)::parameters
  select type(estimator)
  type is(ridge);estimator%alpha=parameters%items(1)%value%as_real()
  class default;call require(.false.,'unexpected curve setter type')
  end select
 end subroutine
end program
