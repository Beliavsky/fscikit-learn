program reference_hist_validation_split_driver
  use sklearn_resampling, only: shuffle_split,stratified_shuffle_split,index_split
  use sklearn_legacy_rng, only: legacy_random_state,seed_legacy_uint32
  use sklearn_common, only: dp
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  type(shuffle_split) :: splitter
  type(stratified_shuffle_split) :: stratified
  type(index_split), allocatable :: folds(:)
  type(legacy_random_state) :: rng
  integer(int64) :: seed
  integer, allocatable :: labels(:)
  integer :: kind,n,count,nfolds,j
  real(dp) :: fraction
  read(*,*) kind,n,count,fraction,seed,nfolds
  allocate(labels(n));read(*,*) labels
  call seed_legacy_uint32(rng,seed)
  if(kind==0) then
    splitter%n_splits=nfolds;splitter%test_count=count
    if(fraction>0) splitter%test_size=fraction
    folds=splitter%split(n,rng_state=rng)
  else
    stratified%n_splits=nfolds;stratified%test_count=count
    if(fraction>0) stratified%test_size=fraction
    folds=stratified%split(labels,rng_state=rng)
  end if
  do j=1,nfolds
    print *,folds(j)%train;print *,folds(j)%test
  end do
  print *,[(rng%raw_uint32(),j=1,17)]
end program
