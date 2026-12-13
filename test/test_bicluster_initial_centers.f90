program test_bicluster_initial_centers
  use sklearn_common,only:dp,require
  use sklearn_bicluster,only:spectral_coclustering,spectral_biclustering
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(spectral_coclustering)::co,once
  type(spectral_biclustering)::bi,one_bi
  real(dp)::x(31,23),centers(3,2),piece_centers(3,1)
  integer::i,j,mode
  character(24)::arg
  call get_command_argument(1,arg)
  do j=1,23
    do i=1,31
      x(i,j)=2+.3_dp*sin(real(i*j,dp))+9*merge(1,0,mod(i,3)==mod(j,3))
    end do
  end do
  centers=0;centers(:,1)=[-.1_dp,0._dp,.1_dp];piece_centers(:,1)=[-.3_dp,0._dp,.3_dp]
  co%svd_method='randomized';co%n_clusters=3;co%initial_centers=centers;co%n_init=7
  bi%svd_method='randomized';bi%n_components=3;bi%n_best=1;bi%n_clusters=3
  bi%initial_centers=piece_centers;bi%n_init=7;bi%method='log'
  select case(trim(arg))
  case('shape');co%initial_centers=centers(:2,:);call co%fit(x)
  case('nan');co%initial_centers(1,1)=ieee_value(0._dp,ieee_quiet_nan);call co%fit(x)
  case('projection');bi%n_best=2;call bi%fit(x)
  case('pair');bi%n_row_clusters=3;bi%n_column_clusters=2;call bi%fit(x)
  case('mini_shape');co%mini_batch=.true.;co%initial_centers=centers(:2,:);call co%fit(x)
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(arg)>0)error stop 'guard unexpectedly accepted'
  do mode=0,3
    co%svd_method='randomized';if(mode>=2)co%svd_method='full'
    bi%svd_method=co%svd_method
    co%mini_batch=mod(mode,2)==1;once=co;once%n_init=1
    call co%fit(x);call once%fit(x)
    call require(all(co%row_labels_==once%row_labels_).and.all(co%column_labels_==once%column_labels_),'fixed co-cluster centers force a single initialization')
    call require(all(co%initial_centers==centers),'co-cluster centers are copied')
    call co%fit(csr_from_dense(x));call co%fit(csc_from_dense(x))
    bi%mini_batch=mod(mode,2)==1;one_bi=bi;one_bi%n_init=1
    call bi%fit(x);call one_bi%fit(x)
    call require(all(bi%row_labels_==one_bi%row_labels_).and.all(bi%column_labels_==one_bi%column_labels_),'fixed checkerboard centers force a single initialization')
    call require(all(bi%initial_centers==piece_centers),'checkerboard centers are reused without mutation')
    bi%method='scale';call bi%fit(csr_from_dense(x));call bi%fit(csc_from_dense(x));bi%method='log'
    deallocate(co%initial_centers);call co%fit(x);co%initial_centers=centers
  end do
  print '(a)','Spectral fixed centroid initialization, both centroid solvers and storage refits: PASS'
end program
