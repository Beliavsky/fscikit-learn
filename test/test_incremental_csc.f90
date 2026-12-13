program test_incremental_csc
  use sklearn_common,only:dp,require
  use sklearn_incremental_pca,only:incremental_pca
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_csr
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(incremental_pca)::a,b,c
  type(csc_matrix)::columns,saved,wide
  type(csr_matrix)::rows
  real(dp)::x(37,9),short(12,48)
  real(dp),allocatable::z(:,:),t(:,:),back(:,:)
  integer::i,j,w
  character(24)::arg
  call get_command_argument(1,arg)
  if(arg=='--memory')then
    rows=csr_from_arrays(8,16384,[(i,i=1,9)],[(1,i=1,8)],[(real(i,dp),i=1,8)])
    wide=csc_from_csr(rows);a%n_components=1;a%batch_size=2;call a%fit(wide)
    call require(abs(a%singular_values_(1)-sqrt(42._dp))<1.e-10_dp,'wide CSC streamed singular value')
    call require(abs(a%mean_(1)-4.5_dp)<1.e-12_dp.and.abs(a%var_(1)-5.25_dp)<1.e-12_dp,'wide CSC moments')
    call require(abs(a%components_(1,1)-1)<1.e-12_dp,'wide CSC component')
    call require(all(shape(a%components_)==[1,16384]),'wide CSC thin fitted shape')
    print '(a)','IncrementalPCA CSC 8 by 16384 thin memory: PASS';stop
  end if
  do j=1,9
    do i=1,37
      x(i,j)=sin(.17_dp*i*j)+.1_dp*j
      if(mod(i+j,3)==0)x(i,j)=0
    end do
  end do
  columns=csc_from_dense(x,store_zeros=.true.);saved=columns
  a%n_components=3;a%batch_size=7
  select case(trim(arg))
  case('partial');call a%partial_fit(columns)
  case('nan');columns%data(1)=ieee_value(0._dp,ieee_quiet_nan);call a%fit(columns)
  case('width');call a%fit(columns);z=a%transform(csc_from_dense(x(:,:8)))
  case('inverse_width');call a%fit(columns);z=a%inverse_transform(columns)
  case('unfitted');z=a%transform(columns)
  case('');continue
  case default;error stop 'unknown guard'
  end select
  if(len_trim(arg)>0)error stop 'guard unexpectedly accepted'
  do w=0,1
    a%whiten=w==1;b=a;c=a
    z=a%fit_transform(columns);t=b%fit_transform(x)
    call require(maxval(abs(z-t))<1.e-10_dp,'CSC fit_transform equals dense fit')
    call c%fit(columns);t=c%transform(columns)
    call require(maxval(abs(z-t))<1.e-10_dp,'CSC separate fit')
    back=a%inverse_transform(csc_from_dense(z));t=b%inverse_transform(z)
    call require(maxval(abs(back-t))<1.e-10_dp,'CSC inverse whitening')
    back=a%inverse_transform(csr_from_dense(z))
    call require(maxval(abs(back-t))<1.e-10_dp,'CSR inverse whitening')
    call require(all(columns%data==saved%data).and.all(columns%indices==saved%indices).and.all(columns%indptr==saved%indptr),'CSC ownership')
  end do
  columns%data=[columns%data,ieee_value(0._dp,ieee_quiet_nan)];columns%indices=[columns%indices,1]
  call a%fit(columns);z=a%transform(columns)
  call require(ieee_is_nan(columns%data(size(columns%data))),'inactive CSC NaN accepted and preserved')
  do j=1,48
    do i=1,12
      short(i,j)=sin(.13_dp*i*j)+cos(.37_dp*i+.11_dp*j)
    end do
  end do
  a=incremental_pca();a%n_components=2;a%batch_size=4;b=a
  z=a%fit_transform(csc_from_dense(short));t=b%fit_transform(short)
  call require(maxval(abs(z-t))<1.e-10_dp,'wide CSC/dense thin update')
  call require(maxval(abs(matmul(a%components_,transpose(a%components_))-reshape([1._dp,0._dp,0._dp,1._dp],[2,2])))<1.e-10_dp,'thin components orthogonal')
  print '(a)','IncrementalPCA CSC batching, inverse, ownership and thin updates: PASS'
end program
