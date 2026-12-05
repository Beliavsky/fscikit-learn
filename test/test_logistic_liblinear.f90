program test_logistic_liblinear
  use sklearn_common,only:dp,require,sigmoid
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model,reference
  type(logistic_regression_cv)::cv
  real(dp)::x(45,3),weight(45),g(4),w(4),term,violation
  real(dp),allocatable::coef(:,:),bias(:)
  integer::y(45),i,j,mode
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    y(i)=merge(4,-7,mod(i,2)==0);weight(i)=.2_dp+real(mod(i,7),dp)/5
  end do
  do mode=1,3
    model%solver='liblinear';model%penalty='l2';if(mode==2)model%penalty='l1'
    model%dual=mode==3;model%random_state=17;model%intercept_scaling=3
    model%tol=1.e-9_dp;model%max_iter=2000;model%c=.7_dp
    call model%fit(csr_from_dense(x),y,weight)
    call require(model%converged_.and.model%solver_used_=='liblinear'.and.model%multi_class_used_=='ovr','actual LIBLINEAR solver dispatch')
    w(:3)=model%coef_(1,:);w(4)=model%intercept_(1)/model%intercept_scaling;g=0
    do i=1,45
      term=model%c*weight(i)*(sigmoid(sum(w(:3)*x(i,:))+w(4)*model%intercept_scaling)-merge(1._dp,0._dp,y(i)==4))
      g(:3)=g(:3)+term*x(i,:);g(4)=g(4)+term*model%intercept_scaling
    end do
    if(mode==2)then
      do j=1,4
        if(w(j)>0)then
          g(j)=g(j)+1
        else if(w(j)<0)then
          g(j)=g(j)-1
        else
          g(j)=max(abs(g(j))-1,0._dp)
        end if
      end do
    else
      g=g+w
    end if
    violation=maxval(abs(g));call require(violation<1.e-6_dp,'independent regularized objective KKT condition includes synthetic intercept')
    reference=model;reference%warm_start=.false.;call reference%fit(x,y,weight)
    model%warm_start=.true.;model%coef_=reshape([999._dp],[1,1]);model%intercept_=[real(dp)::]
    call model%fit(x,y,weight)
    call require(maxval(abs(model%coef_-reference%coef_))<1.e-13_dp.and.maxval(abs(model%intercept_-reference%intercept_))<1.e-13_dp, &
      'LIBLINEAR ignores malformed learned warm state and starts cold')
    cv%solver='liblinear';cv%penalty=model%penalty;cv%dual=model%dual;cv%intercept_scaling=3;cv%random_state=17
    cv%max_iter=2000;cv%tol=1.e-9_dp;cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3
    call cv%fit(csr_from_dense(x),y,weight)
    reference%dual=.false.;reference%intercept_scaling=1;reference%c=cv%c_(1)
    call reference%fit(x,y,weight)
    call require(maxval(abs(cv%coef_-reference%coef_))<1.e-12_dp.and.maxval(abs(cv%intercept_-reference%intercept_))<1.e-12_dp, &
      'sklearn 1.6.1 CV final refit uses primal formulation and unit intercept scaling')
  end do
  print *,'LIBLINEAR logistic primal/dual KKT, ignored warm state and CV refit controls: PASS'
end program
