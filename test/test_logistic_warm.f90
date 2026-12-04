program test_logistic_warm
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression
  use sklearn_sparse,only:csr_from_dense
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_class_weight,only:class_weight_map
  implicit none
  type(logistic_regression)::model,cold,fresh
  type(class_weight_map)::mapping
  real(dp)::x(60,3),weight(60)
  real(dp),allocatable::before(:,:),bias(:)
  integer::y(60),i,mode
  character(16),parameter::modes(3)=[character(16)::'ovr','multinomial','auto']
  do i=1,60
    x(i,:)=[sin(.2_dp*i),cos(.4_dp*i),real(mod(i,5),dp)/5]
    y(i)=mod(i,3)*11-7;weight(i)=.3_dp+real(mod(i,7),dp)/4
  end do
  do mode=1,3
    model=fresh;model%solver='lbfgs';model%multi_class=modes(mode);model%warm_start=.true.
    model%max_iter=2;model%tol=1.e-10_dp
    call model%fit(x,y,weight);before=model%coef_;bias=model%intercept_
    cold=model;cold%warm_start=.false.;call cold%fit(csr_from_dense(x),y,weight)
    call require(maxval(abs(cold%coef_-before))<1.e-12_dp,'cold fitting restarts the same two-step trajectory')
    call model%fit(csr_from_dense(x),y,weight)
    call require(maxval(abs(model%coef_-before))>1.e-7_dp,'warm CSR fitting advances from prior dense coefficients')
    model%max_iter=400;call model%fit(x,y,weight)
    cold%max_iter=400;call cold%fit(x,y,weight)
    call require(maxval(abs(model%coef_-cold%coef_))<1.e-6_dp,'warm and cold fits reach the same regularized solution')
    mapping%labels=[-7,4,15];mapping%weights=[.5_dp,1._dp,2._dp]
    call model%set_class_weight(mapping);model%c=.3_dp
    call reset_sgd_fit(model)
    call require(model%warm_start.and.model%c==.3_dp.and.model%class_weight_mode=='custom','clone preserves logistic controls')
    call require(all(model%class_weights%weights==mapping%weights),'clone preserves independent class-weight map')
    call require(.not.allocated(model%coef_).and..not.allocated(model%intercept_).and..not.allocated(model%classes_), &
      'clone discards fitted logistic arrays')
    call require(model%n_iter_==0.and..not.model%converged_.and..not.allocated(model%n_iter_per_class_), &
      'clone discards fitted logistic diagnostics')
    deallocate(mapping%labels,mapping%weights)
  end do
  model=fresh;model%warm_start=.true.;call model%fit(x,y)
  before=model%coef_;bias=model%intercept_;model%max_iter=0;call model%fit(x,y)
  call require(all(model%coef_==before).and.maxval(abs(model%intercept_-bias))<16*epsilon(1._dp), &
    'native Newton zero-step warm start retains coefficients and centered intercept gauge')
  print *,'Logistic warm fitting and constructor-only clones: PASS'
end program
