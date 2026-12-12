program test_logistic_defaults
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
 use sklearn_sparse,only:csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(logistic_regression)::model
 type(logistic_regression_cv)::cv
 real(dp)::x(3,2),train(8,2)
 real(dp),allocatable::a(:,:),b(:,:)
 integer::i
 character(32)::mode
 call require(model%solver=='lbfgs'.and.model%tol==1.e-4_dp.and.model%max_iter==100,'LogisticRegression defaults match sklearn')
 call require(cv%solver=='lbfgs'.and.cv%tol==1.e-4_dp.and.cv%max_iter==100,'LogisticRegressionCV inherits sklearn defaults')
 x(:,1)=[0._dp,1000._dp,-1000._dp];x(:,2)=0
 call get_command_argument(1,mode)
 if(trim(mode)=='unfitted')then
  a=model%predict_log_proba(x);error stop 'unfitted logistic log probabilities were accepted'
 end if
 model%classes_=[3,7];allocate(model%coef_(1,2));model%coef_(1,:)=[1._dp,-.5_dp];model%intercept_=[0._dp]
 a=model%predict_log_proba(x)
 call require(all(shape(a)==[3,2]).and.maxval(abs(a(1,:)+log(2._dp)))<1.e-15_dp,'binary log probabilities at the decision boundary')
 call require(.not.ieee_is_finite(a(2,1)).and.a(2,1)<0.and.a(2,2)==0,'positive saturated log probabilities')
 call require(.not.ieee_is_finite(a(3,2)).and.a(3,2)<0.and.a(3,1)==0,'negative saturated log probabilities')
 b=model%predict_log_proba(csr_from_dense(x))
 call require(all(a==b),'dense and CSR public log-probability methods preserve infinities')
 cv%classes_=model%classes_;cv%coef_=model%coef_;cv%intercept_=model%intercept_
 b=cv%predict_log_proba(x)
 call require(all(a==b),'LogisticRegressionCV inherits public log probabilities')
 train(:,1)=[-3._dp,-2._dp,-1._dp,-.5_dp,.5_dp,1._dp,2._dp,3._dp]
 train(:,2)=[(sin(real(i,dp)),i=1,8)]
 call model%fit(train,[3,3,3,3,7,7,7,7])
 call require(model%solver_used_=='lbfgs'.and.model%n_iter_<=100,'default fitting dispatches the actual L-BFGS solver')
 print *,'sklearn logistic defaults, inherited API and finite/saturated dense/CSR log probabilities passed'
end program
