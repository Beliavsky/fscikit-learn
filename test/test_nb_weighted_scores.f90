program test_nb_weighted_scores
  use sklearn_common,only:dp,require
  use sklearn_naive_bayes,only:gaussian_nb,categorical_nb
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  implicit none
  type(gaussian_nb)::gaussian
  type(categorical_nb)::categorical
  real(dp)::x(6,1),q(4,1),w(4),value
  real(dp),allocatable::counts(:),mean(:,:),variance(:,:)
  integer::y(6),truth(4)
  character(32)::mode
  call get_command_argument(1,mode)
  x(:,1)=[0._dp,0._dp,1._dp,2._dp,3._dp,3._dp];y=[-4,-4,-4,7,7,7]
  q(:,1)=[0._dp,0._dp,3._dp,3._dp];truth=[-4,7,7,-4]
  call gaussian%fit(x,y);call categorical%fit(x,y)
  w=[1._dp,2._dp,3._dp,4._dp]
  select case(trim(mode))
  case('gaussian_zero');value=gaussian%score(q,truth,[1._dp,-1._dp,1._dp,-1._dp])
  case('categorical_zero');value=categorical%score(q,truth,[1._dp,-1._dp,1._dp,-1._dp])
  case('gaussian_nan')
    w(1)=ieee_value(0._dp,ieee_quiet_nan);value=gaussian%score(q,truth,w)
    call require(ieee_is_nan(value),'Gaussian NaN score weight result')
    print *,'Nonfinite NB score weights: PASS';stop
  case('categorical_inf')
    w(1)=ieee_value(0._dp,ieee_positive_inf);value=categorical%score(q,truth,w)
    call require(ieee_is_nan(value),'Categorical infinite score weight result')
    print *,'Nonfinite NB score weights: PASS';stop
  case('gaussian_size');value=gaussian%score(q,truth,w(:3))
  case('categorical_size');value=categorical%score(q,truth,w(:3))
  end select
  call require(len_trim(mode)==0,'weighted NB score guard unexpectedly accepted')
  counts=gaussian%class_count_;mean=gaussian%theta_;variance=gaussian%var_
  call require(abs(gaussian%score(q,truth,w)-.4_dp)<1.e-14_dp,'weighted Gaussian accuracy')
  call require(abs(categorical%score(q,truth,w)-.4_dp)<1.e-14_dp,'weighted Categorical accuracy')
  w=[2._dp,-1._dp,2._dp,-1._dp]
  call require(abs(gaussian%score(q,truth,w)-2._dp)<1.e-14_dp,'signed Gaussian score outside unit interval')
  call require(abs(categorical%score(q,truth,w)-2._dp)<1.e-14_dp,'signed Categorical score outside unit interval')
  call require(gaussian%score(q,truth)==.5_dp.and.categorical%score(q,truth)==.5_dp,'unweighted NB accuracy')
  call require(all(gaussian%class_count_==counts).and.all(gaussian%theta_==mean).and.all(gaussian%var_==variance), &
    'scoring preserves Gaussian state')
  print *,'Gaussian and Categorical NB weighted scoring: PASS'
end program
