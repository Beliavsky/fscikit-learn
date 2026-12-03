program test_paired_sparse
  use sklearn_pairwise_measures,only:paired_euclidean_distances,paired_manhattan_distances,paired_cosine_distances
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:),dense(:,:)
  real(dp)::expected
  character(30)::mode
  call get_command_argument(1,mode)
  x=csr_from_arrays(2,3,[1,4,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(2,3,[1,2,3],[1,2],[2._dp,1._dp])
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('empty');x=csr_from_arrays(0,3,[1],[integer::],[real(dp)::])
    case('features');y%n_cols=4
    case('samples');y=csr_from_arrays(1,3,[1,2],[1],[2._dp])
    case('nan');x%data(1)=ieee_value(0._dp,ieee_quiet_nan)
    case('inf');y%data(1)=ieee_value(0._dp,ieee_positive_inf)
    case('index');x%indices(1)=4
    case('pointer');x%indptr(3)=1
    case('dense_nan')
      dense=y%to_dense();dense(1,1)=ieee_value(0._dp,ieee_quiet_nan)
      d=paired_cosine_distances(x,dense);error stop 'guard unexpectedly returned'
    end select
    d=paired_euclidean_distances(x,y);error stop 'guard unexpectedly returned'
  end if
  d=paired_euclidean_distances(x,y);call require(all(d==2),'raw CSR Euclidean coalesces duplicates in subtraction')
  d=paired_manhattan_distances(x,y);call require(all(d==2),'raw CSR Manhattan subtraction')
  expected=.5_dp*((2/sqrt(6._dp)-1)**2+(2/sqrt(6._dp))**2)
  d=paired_cosine_distances(x,y)
  call require(abs(d(1)-expected)<1.e-14_dp.and.d(2)==0,'sparse cosine normalizes raw entries before duplicate sums')
  dense=y%to_dense();d=paired_cosine_distances(x,dense)
  call require(abs(d(1)-expected)<1.e-14_dp,'mixed sparse/dense raw normalization')
  d=paired_cosine_distances(dense,x)
  call require(abs(d(1)-expected)<1.e-14_dp,'mixed dense/sparse symmetry')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'raw CSR input preserved')
  x=csr_from_arrays(1,2,[1,3],[1,1],[1.e308_dp,1.e308_dp]);y=x
  d=paired_euclidean_distances(x,y);call require(ieee_is_nan(d(1)),'duplicate overflow minus overflow remains quiet NaN')
  d=paired_manhattan_distances(x,y);call require(ieee_is_nan(d(1)),'Manhattan keeps computed NaN')
  d=paired_cosine_distances(x,y);call require(d(1)==0,'overflowed sparse normalization yields structural zero difference')
  ! Pure CSR scratch space depends on row entries, even with billion-column metadata.
  x=csr_from_arrays(2,1000000000,[1,4,5],[1000000000,1,1000000000,7],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(2,1000000000,[1,2,3],[1,7],[2._dp,1._dp])
  d=paired_euclidean_distances(x,y);call require(all(d==2),'wide raw CSR Euclidean stays sparse')
  d=paired_manhattan_distances(x,y);call require(all(d==2),'wide raw CSR Manhattan stays sparse')
  d=paired_cosine_distances(x,y);call require(abs(d(1)-expected)<1.e-14_dp,'wide raw CSR cosine stays sparse')
  print *, 'Raw paired CSR distances and billion-column memory tests passed'
end program
