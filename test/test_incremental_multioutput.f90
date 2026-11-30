program test_incremental_multioutput
 use sklearn_common,only:dp,require
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,label_set,regressor_chain
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_linear_model,only:perceptron,passive_aggressive_classifier,passive_aggressive_regressor,linear_regression
 implicit none
 type(multi_output_classifier)::mc
 type(multi_output_regressor)::mr
 type(regressor_chain)::chain
 type(linear_regression)::ols
 real(dp),allocatable::predicted(:,:)
 type(multinomial_nb)::m
 type(bernoulli_nb)::b
 type(complement_nb)::c
 type(perceptron)::p
 type(passive_aggressive_classifier)::pac
 type(passive_aggressive_regressor)::par
 type(label_set)::classes(2)
 real(dp)::x(36,3),y(36,2),weights(12)
 integer::labels(36,2),i,j,k
 do i=1,36
  x(i,:)=[real(mod(i,5)+1,dp),real(mod(i,7)+1,dp),real(mod(i,3)+1,dp)]
  labels(i,:)=[mod(i,2),mod(i/2,2)];y(i,:)=[real(i,dp)/36,real(mod(i,5),dp)]
 end do
 weights=2
 do j=1,2;classes(j)%values=[0,1];end do
 m%alpha_per_feature=[.2_dp,.3_dp,.4_dp];c%alpha_per_feature=m%alpha_per_feature
 c%norm=.true.;b%binarize_threshold=3;m%fit_prior=.false.
 call m%fit(x,labels(:,1));call b%fit(x,labels(:,1));call c%fit(x,labels(:,1))
 do k=1,3
  mc=multi_output_classifier()
  select case(k)
  case(1);call mc%partial_fit(x(:12,:),labels(:12,:),m,classes,weights)
  case(2);call mc%partial_fit(x(:12,:),labels(:12,:),b,classes,weights)
  case(3);call mc%partial_fit(x(:12,:),labels(:12,:),c,classes,weights)
  end select
  call require(.not.allocated(mc%classes_),'partial_fit must not synthesize wrapper classes_')
  do j=1,2
   select type(base=>mc%estimators_(j)%estimator_)
   class is(multinomial_nb)
    call require(sum(base%class_count_)==24,'first independent NB clone contains prototype counts')
   end select
  end do
  call mc%partial_fit(x(13:24,:),labels(13:24,:),sample_weight=weights)
  do j=1,2
   select type(base=>mc%estimators_(j)%estimator_)
   class is(multinomial_nb)
    call require(sum(base%class_count_)==48,'independent NB streaming state was lost')
   end select
  end do
 end do
 call require(sum(m%class_count_)==36.and.sum(b%class_count_)==36.and.sum(c%class_count_)==36, &
  'independent wrapper modified a fitted NB prototype')
 p%max_iter=4;p%tol=-1;p%shuffle=.false.;p%warm_start=.true.;p%eta0=.1_dp
 pac%max_iter=4;pac%tol=-1;pac%shuffle=.false.;pac%warm_start=.true.;pac%average=3
 par%max_iter=4;par%tol=-1;par%shuffle=.false.;par%warm_start=.true.;par%average=3
 call p%fit(x,labels(:,1));call pac%fit(x,labels(:,1));call par%fit(x,y(:,1))
 mc=multi_output_classifier();call mc%partial_fit(x(:12,:),labels(:12,:),p,classes)
 call mc%partial_fit(x(13:24,:),labels(13:24,:))
 do j=1,2
  select type(base=>mc%estimators_(j)%estimator_)
  type is(perceptron)
   call require(base%t_==25.and.base%warm_start,'Perceptron clone/update state mismatch')
  end select
 end do
 mc=multi_output_classifier();call mc%partial_fit(x(:12,:),labels(:12,:),pac,classes)
 call mc%partial_fit(x(13:24,:),labels(13:24,:))
 do j=1,2
  select type(base=>mc%estimators_(j)%estimator_)
  type is(passive_aggressive_classifier)
   call require(base%t_==25.and.base%average==3,'PAC clone/update state mismatch')
  end select
 end do
 call mr%partial_fit(x(:12,:),y(:12,:),par);call mr%partial_fit(x(13:24,:),y(13:24,:))
 do j=1,2
  select type(base=>mr%estimators_(j)%estimator_)
  type is(passive_aggressive_regressor)
   call require(base%t_==25.and.base%average==3,'PAR clone/update state mismatch')
  end select
 end do
 call require(p%t_==145.and.pac%t_==145.and.par%t_==145,'wrapper modified a fitted linear prototype')
 ! Weighted OLS is supported: rejection probes must use an unweighted base.
 y(:,1)=2*x(:,1)-x(:,2)+1;y(:,2)=x(:,2)+x(:,3)-2
 call mr%fit(x,y,ols,sample_weight=[(real(i,dp)/36,i=1,36)])
 predicted=mr%predict(x)
 call require(maxval(abs(predicted-y))<1.e-10_dp,'weighted independent OLS fit failed')
 call chain%fit(x,y,ols,sample_weight=[(real(i,dp)/36,i=1,36)])
 predicted=chain%predict(x)
 call require(maxval(abs(predicted-y))<1.e-10_dp,'weighted OLS chain fit failed')
 print *,'incremental multioutput tests passed'
end program
