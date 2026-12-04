program test_logistic_newton_cg
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_from_dense
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_class_weight,only:class_weight_map
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_get_halting_mode
  use sklearn_logistic_newton_cg,only:logistic_cg_loss_gradient,logistic_cg_hessian_product
  implicit none
  type(logistic_regression)::model,reference
  type(logistic_regression_cv)::cv
  type(class_weight_map)::mapping
  real(dp)::x(45,3),weight(45),point(3,4),direction(3,4),g(3,4),plus(3,4),minus(3,4),product(3,4),curve(45,3),loss
  real(dp),allocatable::saved(:,:),prob(:,:),other(:,:)
  integer::y(45),target(45),i,j,mode
  logical::old_flags(size(ieee_all)),new_flags(size(ieee_all)),old_modes(size(ieee_all)),new_modes(size(ieee_all))
  character(16),parameter::modes(3)=[character(16)::'auto','ovr','multinomial']
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    target(i)=mod(i,3);y(i)=target(i)*11-7;weight(i)=.2_dp+real(mod(i,7),dp)/5
  end do
  point=reshape([(real(i,dp)/37,i=1,12)],[3,4]);direction=.7_dp-point
  call logistic_cg_loss_gradient(point,target,weight,.13_dp,loss,g,dense=x,curvature=curve)
  call logistic_cg_hessian_product(curve,direction,weight,.13_dp,product,sparse=csr_from_dense(x))
  call logistic_cg_loss_gradient(point+1.e-5_dp*direction,target,weight,.13_dp,loss,plus,dense=x)
  call logistic_cg_loss_gradient(point-1.e-5_dp*direction,target,weight,.13_dp,loss,minus,dense=x)
  call require(maxval(abs(product-(plus-minus)/2.e-5_dp))<1.e-9_dp,'multinomial matrix-free Hessian-vector finite difference')
  do mode=1,3
    model%solver='newton-cg';model%multi_class=modes(mode);model%tol=1.e-9_dp;model%c=.7_dp;model%max_iter=100
    call model%set_class_weight('balanced');call model%fit(csr_from_dense(x),y,weight)
    call require(model%solver_used_=='newton-cg'.and.model%converged_,'actual Newton-CG fit and status')
    reference=model;reference%solver='lbfgs';call reference%fit(x,y,weight)
    prob=model%predict_proba(x);other=reference%predict_proba(x)
    call require(maxval(abs(prob-other))<1.e-6_dp,'Newton-CG and L-BFGS regularized optima')
    model%warm_start=.true.;saved=model%coef_;model%max_iter=0;call model%fit(x,y,weight)
    call require(model%n_iter_==0.and.all(model%coef_==saved),'Newton-CG zero-iteration warm fits retain initial point')
    model%warm_start=.false.;call model%fit(x,y,weight)
    call require(all(model%coef_==0).and.all(model%intercept_==0),'Newton-CG zero-iteration cold fit remains zero')
    cv%solver='newton-cg';cv%multi_class=modes(mode);cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3;cv%tol=1.e-8_dp
    call cv%fit(csr_from_dense(x),y,weight)
    call require(cv%solver_used_=='newton-cg'.and.cv%all_cv_converged_,'Newton-CG CSR CV paths and refit')
    call require(size(cv%n_iter_paths_,2)==3.and.size(cv%coefs_paths_,4)==4,'Newton-CG CV structured path layout')
  end do
  model%multi_class='multinomial';model%max_iter=2;model%warm_start=.false.
  mapping%labels=[-7];mapping%weights=[ieee_value(0._dp,ieee_quiet_nan)]
  call model%set_class_weight(mapping);call model%fit(x,y,weight)
  call require(any(ieee_is_nan(model%coef_)).and..not.model%converged_,'Newton-CG retains nonfinite Source fitted outcomes')
  call ieee_get_flag(ieee_all,old_flags);call ieee_get_halting_mode(ieee_all,old_modes)
  prob=model%predict_proba(csr_from_dense(x));target=model%predict(x)
  call ieee_get_flag(ieee_all,new_flags);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(old_flags.eqv.new_flags).and.all(old_modes.eqv.new_modes),'nonfinite logistic queries preserve IEEE state')
  call require(all(ieee_is_nan(prob)).and.all(target==-7),'all-NaN probabilities and first-label predictions follow Source')
  model%coef_=0;model%coef_(2,:)=ieee_value(0._dp,ieee_quiet_nan);model%intercept_=0
  target=model%predict(csr_from_dense(x))
  call require(all(target==4),'logistic argmax chooses the first NaN decision even after finite columns')
  model%classes_=[-7,4];model%coef_=reshape([ieee_value(0._dp,ieee_quiet_nan),0._dp,0._dp],[1,3])
  model%intercept_=[0._dp];target=model%predict(x);prob=model%predict_proba(csr_from_dense(x))
  call require(all(target==-7).and.all(ieee_is_nan(prob)),'binary NaN decisions predict the first class with NaN probabilities')
  print *,'Logistic Newton-CG Hessian products, fitting, warm starts and sparse CV: PASS'
end program
