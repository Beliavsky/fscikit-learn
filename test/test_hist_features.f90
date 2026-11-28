program test_hist_features
  use sklearn, only: dp,hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_common, only: require
  implicit none
  type(hist_gradient_boosting_regressor) :: reg,copy,warm,full
  type(hist_gradient_boosting_classifier) :: clf
  real(dp) :: x(160,7),y(160)
  real(dp), allocatable :: before(:),after(:),proba(:,:)
  integer :: i,j,labels(160)
  do i=1,160
    do j=1,7
      x(i,j)=sin(real(i*(2*j+1),dp))
    end do
    y(i)=x(i,1)*x(i,2)+x(i,2)*x(i,3)+x(i,7)
    labels(i)=merge(-3,7,y(i)>0)
  end do
  reg%max_iter=6;reg%min_samples_leaf=3;reg%max_leaf_nodes=9;reg%max_features=.3_dp
  call reg%fit(x,y);before=reg%predict(x)
  warm=reg;warm%max_iter=2;call warm%fit(x,y)
  copy=warm;warm%warm_start=.true.;copy%warm_start=.true.;warm%max_iter=6;copy%max_iter=6
  call warm%fit(x,y);after=warm%predict(x)
  call require(all(before==after),'feature-subsampled warm start equals cold fit')
  call copy%fit(x,y);after=copy%predict(x)
  call require(all(before==after),'estimator copy independently retains RNG state and cached bits')
  full=reg;full%max_features=1;call full%fit(x,y);before=full%predict(x)
  full%max_features=.999999_dp;call full%fit(x,y);after=full%predict(x)
  call require(all(before==after),'ceiling can retain every feature while advancing RNG')
  reg%interaction_cst='no_interactions';reg%max_features=tiny(1._dp);call reg%fit(x,y)
  do i=1,reg%n_iter_
    j=reg%predictors_(i,1)%nodes_(1)%feature
    call require(all(pack(reg%predictors_(i,1)%nodes_%feature, &
      reg%predictors_(i,1)%nodes_%left/=0)==j),'feature sampling obeys additive paths')
  end do
  clf%max_iter=4;clf%min_samples_leaf=3;clf%max_features=.3_dp
  call clf%fit(x,labels);proba=clf%predict_proba(x)
  call require(maxval(abs(sum(proba,dim=2)-1))<1.e-15_dp,'subsampled classifier probability normalization')
  print *, 'Histogram feature subsampling: PASS'
end program
