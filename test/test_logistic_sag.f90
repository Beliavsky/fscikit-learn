program test_logistic_sag
  use sklearn_common,only:dp,require,sigmoid
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model
  type(logistic_regression_cv)::cv,endpoint
  real(dp)::x(45,3),weight(45),g(3),w(3),term,alpha,beta
  integer::y(45),i,j,mode
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    y(i)=merge(4,-7,mod(i,2)==0);weight(i)=.2_dp+real(mod(i,7),dp)/5
  end do
  ! Independently differentiate the weighted logistic objective, including the
  ! nonsmooth L1 subgradient. No intercept avoids sparse bias stopping effects.
  do mode=1,4
    model%solver='saga';if(mode==1)model%solver='sag'
    model%penalty='l2';model%l1_ratio=.37_dp
    if(mode==3)model%penalty='l1'
    if(mode==4)model%penalty='elasticnet'
    model%fit_intercept=.false.;model%random_state=17
    model%tol=1.e-11_dp;model%max_iter=10000;model%c=.7_dp
    call model%fit(csr_from_dense(x),y,weight)
    call require(model%converged_,'SAG/SAGA converges on strictly regularized fixture')
    alpha=1/model%c;beta=0
    if(mode==3)then
      alpha=0;beta=1/model%c
    else if(mode==4)then
      alpha=(1-model%l1_ratio)/model%c;beta=model%l1_ratio/model%c
    end if
    w=model%coef_(1,:);g=alpha*w
    do i=1,45
      term=weight(i)*(sigmoid(sum(w*x(i,:)))-merge(1._dp,0._dp,y(i)==4))
      g=g+term*x(i,:)
    end do
    do j=1,3
      if(w(j)>0)then
        g(j)=g(j)+beta
      else if(w(j)<0)then
        g(j)=g(j)-beta
      else
        g(j)=max(abs(g(j))-beta,0._dp)
      end if
    end do
    call require(maxval(abs(g))<1.e-7_dp,'independent SAG/SAGA objective KKT')
  end do
  cv%solver='saga';cv%penalty='elasticnet';cv%l1_ratios=[0._dp]
  cv%fit_intercept=.false.;cv%random_state=17;cv%tol=1.e-9_dp;cv%max_iter=3000
  cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3
  endpoint=cv;endpoint%penalty='l2'
  call cv%fit(x,y,weight);call endpoint%fit(x,y,weight)
  call require(maxval(abs(cv%coef_-endpoint%coef_))<1.e-12_dp,'elastic-net zero endpoint equals L2 CV')
  call require(maxval(abs(cv%elastic_coefs_paths_(:,:,:,1,:)-endpoint%coefs_paths_))<1.e-12_dp,'zero endpoint full paths')
  cv%l1_ratios=[1._dp];endpoint%penalty='l1'
  call cv%fit(csr_from_dense(x),y,weight);call endpoint%fit(csr_from_dense(x),y,weight)
  call require(maxval(abs(cv%coef_-endpoint%coef_))<1.e-12_dp,'elastic-net unit endpoint equals L1 CV')
  call require(maxval(abs(cv%elastic_coefs_paths_(:,:,:,1,:)-endpoint%coefs_paths_))<1.e-12_dp,'unit endpoint full paths')
  print *,'SAG/SAGA independent KKT and elastic-net CV endpoint checks: PASS'
end program
