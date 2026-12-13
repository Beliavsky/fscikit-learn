program test_bicluster_randomized
  use sklearn_common,only:dp,require
  use sklearn_bicluster,only:spectral_coclustering,spectral_biclustering
  use sklearn_randomized_svd_core,only:randomized_svd
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(spectral_coclustering)::co,copy
  type(spectral_biclustering)::bi
  type(legacy_random_state)::rng
  real(dp)::x(41,29)
  real(dp),allocatable::s(:),u(:,:),vt(:,:),before(:,:)
  integer::i,j,extra
  character(24)::arg
  call get_command_argument(1,arg)
  do j=1,29
    do i=1,41
      x(i,j)=2+.3_dp*sin(real(i*j,dp))+.2_dp*cos(real(i+2*j,dp))
      if(mod(i,3)==mod(j,3))x(i,j)=x(i,j)+7
    end do
  end do
  co%svd_method='randomized';co%n_clusters=3;co%n_init=2;co%random_state=7
  select case(trim(arg))
  case('method');co%svd_method='unknown';call co%fit(x)
  case('oversampling');co%n_svd_vecs=-2;call co%fit(x)
  case('capacity');co%n_svd_vecs=huge(1);call co%fit(x)
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(arg)>0)error stop 'guard unexpectedly accepted'
  before=x
  do extra=-1,2
    co%n_svd_vecs=extra;call co%fit(x)
    call rng%seed(7)
    if(extra==-1)then
      call randomized_svd(co%normalized_data_,3,rng,s,u,vt,source_contract=.true.)
    else
      call randomized_svd(co%normalized_data_,3,rng,s,u,vt,n_oversamples=extra,source_contract=.true.)
    end if
    call require(maxval(abs(co%singular_values_-s))<1.e-12_dp,'co-clustering randomized spectrum')
    call require(maxval(abs(co%left_vectors_-u(:,2:3)))<1.e-12_dp,'discard leading left vector')
    call require(maxval(abs(co%right_vectors_-transpose(vt(2:3,:))))<1.e-12_dp,'Source randomized sign convention')
    copy=co;call co%fit(x)
    call require(all(copy%row_labels_==co%row_labels_).and.all(copy%column_labels_==co%column_labels_),'repeatable randomized fit')
  end do
  bi%svd_method='randomized';bi%n_svd_vecs=2;bi%n_components=4;bi%n_best=2
  bi%n_row_clusters=3;bi%n_column_clusters=2;bi%n_init=2;bi%random_state=7
  bi%method='log';call bi%fit(transpose(x))
  call rng%seed(7);call randomized_svd(bi%normalized_data_,4,rng,s,u,vt,n_oversamples=2,source_contract=.true.)
  call require(maxval(abs(bi%left_vectors_-u))<1.e-12_dp,'log biclustering keeps leading vector')
  call require(bi%n_biclusters_==6.and.bi%n_rows_==29.and.bi%n_features_in_==41,'wide randomized biclustering')
  bi%method='scale';call bi%fit(x)
  call require(size(bi%left_vectors_,2)==4.and.size(bi%singular_values_)==5,'scale biclustering discards one vector')
  call require(all(x==before),'randomized biclustering preserves input')
  co%svd_method='full';call co%fit(x)
  call require(size(co%left_vectors_,2)==2,'legacy exact backend refit')
  print '(a)','Randomized spectral co-/biclustering controls, RNG, vector convention and refits: PASS'
end program
