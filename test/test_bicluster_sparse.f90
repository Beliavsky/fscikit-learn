program test_bicluster_sparse
  use sklearn_common,only:dp,require
  use sklearn_bicluster,only:spectral_coclustering,spectral_biclustering
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_from_csr
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(spectral_coclustering)::co,dense
  type(spectral_biclustering)::bi,scale
  type(csr_matrix)::x,block,saved
  type(legacy_random_state)::rng
  real(dp)::a(31,23)
  real(dp),allocatable::normalized(:,:)
  integer::i,j,k
  character(24)::arg,solver
  call get_command_argument(1,arg)
  do j=1,23
    do i=1,31
      a(i,j)=0
      if(mod(i+j,5)/=0)a(i,j)=2+.1_dp*sin(real(i*j,dp))+5*merge(1,0,mod(i,3)==mod(j,3))
    end do
  end do
  x=csr_from_dense(a);saved=x
  co%n_clusters=3;co%n_init=2;co%svd_method='randomized'
  bi%n_row_clusters=3;bi%n_column_clusters=2;bi%n_components=3;bi%n_best=2;bi%n_init=2
  bi%svd_method='randomized';bi%method='scale'
  select case(trim(arg))
  case('negative');x%data(1)=-2;call co%fit(x)
  case('nan');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call co%fit(x)
  case('log');bi%method='log';call bi%fit(x)
  case('zero_row');x%data(:x%indptr(2)-1)=0;call co%fit(x)
  case('getter_nan')
    call co%fit(x)
    x%data=[x%data,ieee_value(0._dp,ieee_quiet_nan)];x%indices=[x%indices,1]
    block=co%get_submatrix(0,x)
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(arg)>0)error stop 'guard unexpectedly accepted'
  do k=1,3
    select case(k)
    case(1);solver='randomized'
    case(2);solver='arpack'
    case(3);solver='full'
    end select
    co%svd_method=solver;dense=co
    call rng%seed(19);call co%fit(x,rng)
    call rng%seed(19);call dense%fit(a,rng)
    call require(co%sparse_input_.and..not.allocated(co%normalized_data_),'sparse fit retains only sparse normalized input')
    normalized=co%normalized_sparse_%to_dense()
    call require(maxval(abs(normalized-dense%normalized_data_))<1.e-14_dp,'sparse scale matches normalized dense matrix')
    call require(maxval(abs(co%singular_values_-dense%singular_values_))<1.e-11_dp,'sparse spectrum')
    call require(all(co%row_labels_==dense%row_labels_).and.all(co%column_labels_==dense%column_labels_),'sparse paired labels')
    block=co%get_submatrix(0,x)
    call require(all(shape(block%to_dense())==co%get_shape(0)),'sparse block shape')
    call require(all(x%data==saved%data).and.all(x%indices==saved%indices),'sparse caller input is unchanged')
    call co%fit(a)
    call require(.not.co%sparse_input_.and..not.allocated(co%normalized_sparse_%data),'dense refit clears sparse state')
    call co%fit(csc_from_csr(x))
    call require(co%sparse_input_.and..not.allocated(co%normalized_data_),'CSC refit clears dense state')
    bi%svd_method=solver;bi%method='scale';call bi%fit(x);scale=bi
    bi%method='bistochastic';call bi%fit(csc_from_csr(x))
    call require(bi%n_normalization_iter_==1.and.bi%normalization_converged_,'Source sparse bistochastic one-pass rule')
    call require(all(bi%row_labels_==scale%row_labels_).and.all(bi%column_labels_==scale%column_labels_),'sparse bistochastic uses scale output')
  end do
  print '(a)','Sparse spectral co-/biclustering, solvers, getters and storage refits: PASS'
end program
