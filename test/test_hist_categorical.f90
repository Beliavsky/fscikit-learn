program test_hist_categorical
  use sklearn_common, only: dp,require
  use sklearn_hist_gradient_boosting
  use sklearn_histogram_binning
  use, intrinsic :: iso_fortran_env, only: int16,int64
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(hist_gradient_boosting_regressor) :: reg,saved
  type(hist_gradient_boosting_classifier) :: clf
  type(histogram_bin_mapper) :: mapper
  real(dp) :: x(120,2),y(120),q(6,2),values(4),xb(8,1),nan
  integer :: labels(120),i,k
  integer(int16), allocatable :: bins(:,:)
  real(dp), allocatable :: prediction(:)
  nan=ieee_value(0._dp,ieee_quiet_nan);values=[-7.5_dp,1.25_dp,4.5_dp,9._dp]
  x=0
  do i=1,120
    k=mod(i-1,4)+1;x(i,2)=values(k);y(i)=merge(2._dp,-2._dp,mod(k,2)==1)
    labels(i)=merge(7,-3,y(i)>0)
  end do
  q=0;q(:,2)=[values,nan,999._dp]
  reg%categorical_features=[.false.,.true.];reg%max_iter=1;reg%max_leaf_nodes=2
  reg%max_depth=1;reg%min_samples_leaf=1;reg%learning_rate=1
  call reg%fit(x,y)
  prediction=reg%predict(q)
  call require(all(abs(prediction-[2._dp,-2._dp,2._dp,-2._dp,-2._dp,-2._dp])<1e-12_dp), &
    'noncontiguous categorical split and unseen/missing routing')
  call require(all(reg%is_categorical_.eqv.[.false.,.true.]),'categorical mask uses original feature order')
  call require(reg%predictors_(1,1)%nodes_(1)%feature==1,'categorical preprocessing places categories first')
  call require(reg%predictors_(1,1)%nodes_(1)%is_categorical,'categorical split metadata')
  saved=reg
  reg%categorical_features=[.false.,.false.];call reg%fit(x,y)
  call require(all(abs(saved%predict(q)-prediction)<1e-12_dp),'copied categorical encoder owns its state')
  clf%categorical_indices=[2,2];clf%max_iter=1;clf%max_leaf_nodes=2;clf%max_depth=1
  clf%min_samples_leaf=1;clf%learning_rate=1
  call clf%fit(x,labels)
  call require(all(clf%predict(x)==labels),'categorical classifier and duplicate index selection')
  mapper%max_bins=8;mapper%is_categorical=[.true.]
  allocate(mapper%known_categories(1));mapper%known_categories(1)%values=[0._dp,2._dp,7._dp]
  xb(:,1)=[-1._dp,0._dp,1._dp,2._dp,3._dp,7._dp,8._dp,nan]
  call mapper%fit(xb,0_int64);bins=mapper%transform(xb)
  call require(all(int(bins(:,1))==[9,1,2,2,3,3,4,9]),'categorical bin search and negative/missing values')
  call require(mapper%n_bins_non_missing_(1)==3,'category count differs from numeric threshold count')
  print *,'histogram categorical tests passed'
end program
