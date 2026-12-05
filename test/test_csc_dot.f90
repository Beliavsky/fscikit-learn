program test_csc_dot
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
  use sklearn_sparse_dot,only:safe_sparse_dot
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::a,b,c
  type(csr_matrix)::ar,br,cr
  real(dp),allocatable::v(:),d(:,:),t(:,:,:)
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  integer::i
  a=csc_from_arrays(2,3,[1,3,4,5],[1,2,1,2],[1._dp,2._dp,3._dp,4._dp])
  b=csc_from_arrays(3,2,[1,3,4],[1,3,2],[5._dp,6._dp,7._dp])
  call safe_sparse_dot(a,b,c)
  call require(all(c%indptr==[1,3,4]).and.all(c%indices==[2,1,1]).and.all(c%data==[34._dp,5._dp,21._dp]), &
    'CSC product uses transposed factors and Source raw output order')
  call safe_sparse_dot(a,b,d)
  call require(all(d==reshape([5._dp,34._dp,21._dp,0._dp],[2,2])),'CSC product dense output')
  ar=csr_from_csc(a);br=csr_from_csc(b)
  call safe_sparse_dot(a,br,c);call require(all(c%data==[34._dp,5._dp,21._dp]),'CSC/CSR output retains CSC traversal')
  call safe_sparse_dot(ar,b,cr);call require(all(cr%to_dense()==d),'CSR/CSC output retains CSR format')
  call safe_sparse_dot(a,[1._dp,1._dp,1._dp],v);call require(all(v==[4._dp,6._dp]),'CSC times vector')
  call safe_sparse_dot([1._dp,1._dp,1._dp],b,v);call require(all(v==[11._dp,7._dp]),'vector times CSC')
  call safe_sparse_dot(a,reshape([1._dp,1._dp,1._dp,1._dp,1._dp,1._dp],[3,2]),d)
  call require(all(d(1,:)==4).and.all(d(2,:)==6),'CSC times dense matrix')
  call safe_sparse_dot(a,spread(spread([1._dp,1._dp,1._dp],1,2),3,2),t)
  call require(all(t(1,:,:)==4).and.all(t(2,:,:)==6),'CSC times rank-three tensor')
  call safe_sparse_dot(spread(spread([1._dp,1._dp,1._dp],1,2),1,2),b,t)
  call require(all(t(:,:,1)==11).and.all(t(:,:,2)==7),'rank-three tensor times CSC')
  b=csc_from_arrays(3,1,[1,4],[3,1,2,1],[1.e16_dp,-1.e16_dp,1._dp,99._dp])
  call safe_sparse_dot([1._dp,1._dp,1._dp],b,v)
  call require(v(1)==1.and.size(b%data)==4.and.b%data(4)==99,'dense/CSC preserves unsorted cancellation order and input tail')
  a=csc_from_arrays(1,1,[1,2],[1],[0._dp])
  b=csc_from_arrays(1,1,[1,2],[1],[ieee_value(0._dp,ieee_positive_inf)])
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  call safe_sparse_dot(a,b,c)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1).and.ieee_is_nan(c%data(1)),'CSC product quiet nonfinite arithmetic and IEEE state')
  call ieee_set_status(status)
  a%n_rows=100000;a%n_cols=100000
  deallocate(a%indptr,a%indices,a%data)
  allocate(a%indptr(100001),a%indices(100000),a%data(100000))
  a%indptr=[(i,i=1,100001)];a%indices=[(i,i=1,100000)];a%data=2
  b=a;b%data=3;call safe_sparse_dot(a,b,c)
  call require(c%nnz()==100000.and.all(c%data==6).and.all(c%indices==a%indices),'large CSC sparse product stays sparse')
  print *,'CSC dot formats, raw order, tensors, IEEE and large sparse product: PASS'
end program
