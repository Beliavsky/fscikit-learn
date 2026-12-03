program test_manhattan_csr
  use sklearn,only:manhattan_distances,dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  integer::i
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  d=manhattan_distances(x,y)
  call require(d(1,1)==2.and.d(2,2)==2.and.d(3,3)==0,'coalesced sparse L1 distances')
  a=x%to_dense();b=y%to_dense()
  call require(all(d==manhattan_distances(x,b)),'sparse/dense L1')
  call require(all(d==manhattan_distances(a,y)),'dense/sparse L1')
  call require(all(d==manhattan_distances(a,b)),'dense L1')
  d=manhattan_distances(a);call require(all([(d(i,i)==0,i=1,3)]),'omitted dense Y')
  d=manhattan_distances(x);call require(all([(d(i,i)==0,i=1,3)]),'omitted sparse Y')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'caller storage remains raw')
  x%n_cols=1000000000;y%n_cols=x%n_cols
  x%indices=[1000000000,1,1000000000,7];y%indices=[1,7]
  d=manhattan_distances(x,y)
  call require(d(1,1)==2.and.d(3,3)==0,'billion-feature Manhattan distances')
  x=csr_from_arrays(1,3,[1,3],[1,1],[1.e308_dp,1.e308_dp])
  call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  d=manhattan_distances(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.new_modes),'all IEEE state is preserved')
  call require(ieee_is_nan(d(1,1)),'coalesced overflow retains source NaN self distance')
  a=reshape([1.e308_dp,-1.e308_dp],[2,1]);d=manhattan_distances(a)
  call require(.not.ieee_is_finite(d(1,2)).and..not.ieee_is_nan(d(1,2)),'quiet dense subtraction overflow')
  print *, 'Raw Manhattan CSR and billion-feature distance passed'
end program
