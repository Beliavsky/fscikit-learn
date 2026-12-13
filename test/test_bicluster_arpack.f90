program test_bicluster_arpack
  use sklearn_common,only:dp,require
  use sklearn_bicluster,only:spectral_coclustering,spectral_biclustering
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(spectral_coclustering)::co,other
  type(spectral_biclustering)::bi
  type(legacy_random_state)::rng,expected,saved
  real(dp)::x(41,29),draw
  real(dp),allocatable::residual(:,:),eye(:,:)
  integer::i,j,mode
  character(24)::arg
  call get_command_argument(1,arg)
  do j=1,29
    do i=1,41
      x(i,j)=2+.3_dp*sin(real(i*j,dp))+.2_dp*cos(real(i+2*j,dp))
      if(mod(i,3)==mod(j,3))x(i,j)=x(i,j)+7
    end do
  end do
  co%svd_method='arpack';co%n_clusters=3;co%n_init=2;co%random_state=7
  select case(trim(arg))
  case('ncv_zero');co%n_svd_vecs=0;call co%fit(x)
  case('ncv_rank');co%n_svd_vecs=3;call co%fit(x)
  case('ncv_dim');co%n_svd_vecs=29;call co%fit(x)
  case('rank');co%n_clusters=3;call co%fit(x(:,:2))
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(arg)>0)error stop 'guard unexpectedly accepted'
  do mode=0,1
    co%n_svd_vecs=-1;if(mode==1)co%n_svd_vecs=8
    call rng%seed(19);call expected%seed(19);saved=rng
    call co%fit(x,rng)
    do i=1,29
      draw=expected%normal()
    end do
    call require(rng%uniform()==expected%uniform(),'ARPACK consumes only the separate initial normal vector')
    other=co;other%random_state=0
    call other%fit(x,saved)
    call require(maxval(abs(other%right_vectors_-co%right_vectors_))<1.e-12_dp,'constructor seed does not restart ARPACK stream')
    call require(all(co%singular_values_(2:)>=co%singular_values_(:2)),'Source ascending ARPACK triplet order')
    residual=matmul(co%normalized_data_,co%right_vectors_)-co%left_vectors_*spread(co%singular_values_(2:),1,41)
    call require(maxval(abs(residual))<1.e-10_dp,'ARPACK retained triplets satisfy normalized operator')
  end do
  bi%svd_method='arpack';bi%n_components=3;bi%n_best=2;bi%n_init=2
  bi%n_row_clusters=3;bi%n_column_clusters=2;bi%method='log';bi%n_svd_vecs=8
  call rng%seed(31);call bi%fit(transpose(x),rng)
  call require(size(bi%singular_values_)==3.and.size(bi%left_vectors_,2)==3,'log retains all ascending triplets')
  bi%method='scale';call bi%fit(x,rng)
  call require(size(bi%singular_values_)==4.and.size(bi%left_vectors_,2)==3,'scale discards first ascending triplet')
  call co%fit(x)
  call require(co%n_biclusters_==3,'process-local default ARPACK stream')
  print '(a)','Spectral ARPACK basis controls, ordering, independent streams and refits: PASS'
end program
