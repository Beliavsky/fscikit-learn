program test_laplacian_csr
  use sklearn_pairwise_measures,only:laplacian_kernel
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  logical::before,after,old
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all))
  integer::i
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  d=laplacian_kernel(x,y,gamma=1._dp)
  call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp.and.d(3,3)==1,'duplicate coalescing and empty rows')
  a=pairwise_kernels(x,y,metric='laplacian',gamma=1._dp)
  call require(all(a==d),'direct and dispatched Laplacian share sparse arithmetic')
  b=y%to_dense();a=laplacian_kernel(x,b,gamma=1._dp)
  call require(all(a==d),'mixed sparse/dense Laplacian')
  b=x%to_dense();a=laplacian_kernel(b,y,gamma=1._dp)
  call require(all(a==d),'mixed dense/sparse Laplacian')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'caller rows unchanged')
  x%n_cols=1000000000;y%n_cols=x%n_cols
  x%indices=[1000000000,1,1000000000,7];y%indices=[1,7]
  d=laplacian_kernel(x,y,gamma=1._dp)
  call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp.and.d(3,3)==1,'billion-feature sparse Laplacian')
  call ieee_set_flag(ieee_all,.false.)
  call ieee_get_flag(ieee_all,flags_before)
  a=pairwise_kernels(x,metric='laplacian')
  call ieee_get_flag(ieee_all,flags_after)
  call require(all(flags_before.eqv.flags_after),'default gamma preserves every IEEE flag')
  call require(all([(a(i,i)==1,i=1,3)]),'sparse self distances')
  call ieee_set_flag(ieee_all,.false.)
  call ieee_get_flag(ieee_all,flags_before)
  a=laplacian_kernel(x)
  call ieee_get_flag(ieee_all,flags_after)
  call require(all(flags_before.eqv.flags_after),'direct default gamma preserves every IEEE flag')
  ! Finite stored inputs can overflow during duplicate coalescing. Match the
  ! source NaN self-distance without leaking exception flags or halting modes.
  x=csr_from_arrays(1,3,[1,3],[1,1],[1.e308_dp,1.e308_dp])
  call ieee_get_flag(ieee_overflow,before)
  call ieee_get_halting_mode(ieee_invalid,old)
  d=laplacian_kernel(x)
  call ieee_get_flag(ieee_overflow,after)
  call require(before.eqv.after,'Laplacian restores IEEE flags')
  call require(ieee_is_nan(d(1,1)),'coalescing overflow retains source NaN self kernel')
  call ieee_get_halting_mode(ieee_invalid,after)
  call require(old.eqv.after,'Laplacian restores halting mode')
  print *, 'Raw Laplacian CSR and billion-feature kernel passed'
end program
