program test_logistic_newton_cholesky
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_from_dense
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_symmetric_solve,only:symmetric_step
  use sklearn_logistic_lbfgs,only:logistic_raw_prediction
  use sklearn_logistic_newton_cg,only:logistic_cg_loss_gradient
  use sklearn_logistic_newton_cholesky,only:logistic_cholesky_gradient_hessian,logistic_newton_cholesky_solve
  implicit none
  type(logistic_regression)::model,reference
  type(logistic_regression_cv)::cv
  real(dp)::x(45,3),collinear(45,3),weight(45),point(3,4),raw(45,3),g(3,4),plus(3,4),minus(3,4),h(12,12),step(2),rcond,loss
  real(dp)::binary_point(1,3),small_h(2,2),small_g(2)
  real(dp),allocatable::prob(:,:),other(:,:)
  integer::y(45),target(45),i,j,mode,iterations
  logical::warning,converged,ok
  character(128)::message
  character(16),parameter::modes(3)=[character(16)::'auto','ovr','multinomial']
  small_h=reshape([0._dp,1._dp,1._dp,0._dp],[2,2]);small_g=[1._dp,2._dp]
  call symmetric_step(small_h,small_g,step,rcond,ok)
  call require(ok.and.maxval(abs(step-[-2._dp,-1._dp]))<1.e-14_dp,'symmetric solver handles indefinite two-by-two pivot')
  small_h=1;call symmetric_step(small_h,small_g,step,rcond,ok)
  call require(.not.ok,'symmetric solver rejects singular matrix')
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    target(i)=mod(i,3);y(i)=target(i)*11-7;weight(i)=.2_dp+real(mod(i,7),dp)/5
  end do
  point=reshape([(real(i,dp)/37,i=1,12)],[3,4])
  call logistic_raw_prediction(point,raw,dense=x)
  call logistic_cholesky_gradient_hessian(point,raw,target,weight,.13_dp,g,h,warning,sparse=csr_from_dense(x))
  call require(.not.warning.and.maxval(abs(h-transpose(h)))<1.e-13_dp,'multinomial full Hessian symmetry')
  do j=1,12
    plus=point;minus=point;plus(mod(j-1,3)+1,(j-1)/3+1)=plus(mod(j-1,3)+1,(j-1)/3+1)+1.e-5_dp
    minus(mod(j-1,3)+1,(j-1)/3+1)=minus(mod(j-1,3)+1,(j-1)/3+1)-1.e-5_dp
    call logistic_cg_loss_gradient(plus,target,weight,.13_dp,loss,g,dense=x);plus=g
    call logistic_cg_loss_gradient(minus,target,weight,.13_dp,loss,g,dense=x);minus=g
    call require(maxval(abs(h(:,j)-reshape((plus-minus)/2.e-5_dp,[12])))<1.e-9_dp,'full Hessian matches finite-difference gradients')
  end do
  collinear=x;collinear(:,3)=collinear(:,2);binary_point=0;target=mod([(i,i=1,45)],2)
  call logistic_newton_cholesky_solve(binary_point,target,weight,0._dp,1.e-9_dp,1,iterations,converged,message,dense=collinear)
  call require(index(message,'->L-BFGS')>0.and.iterations==1,'singular fallback retains uncapped zero-budget L-BFGS iteration')
  do mode=1,3
    model%solver='newton-cholesky';model%multi_class=modes(mode);model%tol=1.e-9_dp;model%c=.7_dp;model%max_iter=100
    call model%set_class_weight('balanced');call model%fit(csr_from_dense(x),y,weight)
    call require(model%solver_used_=='newton-cholesky'.and.model%converged_,'actual Newton-Cholesky fit and status')
    reference=model;reference%solver='lbfgs';call reference%fit(x,y,weight)
    prob=model%predict_proba(x);other=reference%predict_proba(x)
    call require(maxval(abs(prob-other))<1.e-6_dp,'cold regularized Newton-Cholesky and L-BFGS optima')
    cv%solver='newton-cholesky';cv%multi_class=modes(mode);cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3;cv%tol=1.e-8_dp
    call cv%fit(csr_from_dense(x),y,weight)
    call require(cv%solver_used_=='newton-cholesky'.and.cv%all_cv_converged_,'Cholesky CSR CV paths and refit')
  end do
  print *,'Logistic Newton-Cholesky Hessian, indefinite solve, fallback, fitting and CV: PASS'
end program
