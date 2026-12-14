program test_factor_economy
  use sklearn_common,only:dp,require
  use sklearn_factor_analysis,only:factor_analysis
  use sklearn_economy_svd,only:economy_svd_right
  use,intrinsic::ieee_exceptions
  implicit none
  type(factor_analysis)::model
  real(dp)::x(8,257),small(1,7)
  real(dp),allocatable::s(:),vt(:,:),v(:,:),av(:,:),residual(:,:),z(:,:),cov(:,:),target(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),flags(size(ieee_all)),saved(size(ieee_all))
  integer::i,j,method
  do j=1,257
    do i=1,8
      x(i,j)=sin(real(i*j,dp)*.17_dp)+cos(real(i+j,dp)*.31_dp)+.01_dp*j
    end do
  end do
  small(1,:)=[(real(j,dp),j=1,7)]
  call ieee_get_halting_mode(ieee_all,before);call ieee_get_flag(ieee_all,flags)
  call economy_svd_right(small,s,vt)
  call ieee_get_halting_mode(ieee_all,after);call ieee_get_flag(ieee_all,saved)
  call require(all(before.eqv.after).and.all(flags.eqv.saved),'economy SVD preserves IEEE state')
  call require(size(s)==1.and.all(shape(vt)==[1,7]),'scalar wide economy factors')
  call require(abs(s(1)-sqrt(sum(small**2)))<1.e-12_dp,'scalar economy singular value')
  call economy_svd_right(x,s,vt);v=transpose(vt);av=matmul(x,v)
  residual=matmul(transpose(x),av)-v*spread(s*s,1,257)
  call require(maxval(abs(residual))<1.e-9_dp,'wide right singular triplet residuals')
  call require(all(shape(vt)==[8,257]),'wide economy factors avoid feature square')
  do method=0,1
    model%svd_method='lapack';if(method==1)model%svd_method='randomized'
    model%n_components=2;model%max_iter=4;model%tol=0
    call model%fit(x);z=model%transform(x)
    call require(all(shape(model%components_)==[2,257]).and.all(shape(z)==[8,2]),'wide FactorAnalysis fit and transform')
    model%rotation='varimax';call model%fit(transpose(x))
    cov=model%get_covariance();target=matmul(transpose(model%components_),model%components_)
    do j=1,8
      target(j,j)=target(j,j)+model%noise_variance_(j)
    end do
    call require(maxval(abs(cov-target))<1.e-10_dp,'tall refit covariance and rotated factors')
    model%rotation='none';model%n_components=0;call model%fit(x)
    call require(all(shape(model%components_)==[0,257]),'zero-component wide fit')
  end do
  print '(a)','Economy SVD, wide/tall FactorAnalysis, refits and IEEE preservation: PASS'
end program
