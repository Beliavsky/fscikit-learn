program test_euclidean_csr
  use sklearn,only:euclidean_distances,dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:real32,int64
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix),target::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  real(dp)::xx(3),yy(3)
  real(dp)::za(1,1)=0,zb(2,1)=0
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  integer::i
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  d=euclidean_distances(x,y,squared=.true.)
  call require(d(1,1)==2.and.d(2,2)==4.and.d(3,3)==0,'stored-entry squared norms')
  a=x%to_dense();b=y%to_dense();d=euclidean_distances(a,b,squared=.true.)
  call require(d(1,1)==4,'dense side has coalesced rather than stored-entry norms')
  d=euclidean_distances(x,b);call require(abs(d(1,1)-sqrt(2._dp))<1.e-14_dp,'mixed sparse/dense Euclidean')
  d=euclidean_distances(a,y);call require(d(1,1)==2,'mixed dense/sparse Euclidean')
  xx=[10._dp,20._dp,30._dp];yy=[40._dp,50._dp,60._dp]
  d=euclidean_distances(x,y,squared=.true.,x_norm_squared=xx,y_norm_squared=reshape(yy,[1,3]))
  call require(d(1,1)==42,'supplied norms override calculated row norms')
  d=euclidean_distances(x,squared=.true.,x_norm_squared=reshape(xx,[3,1]),y_norm_squared=yy)
  call require(d(1,2)==30.and.all([(d(i,i)==0,i=1,3)]),'self calls reuse X norms and force zero diagonal')
  d=euclidean_distances(x,x,squared=.true.,x_norm_squared=xx,y_norm_squared=yy)
  call require(d(1,2)==30.and.d(1,1)==0,'explicit associated inputs use self conventions')
  d=euclidean_distances(x,y,squared=.true.,x_norm_squared=real(xx,real32),y_norm_squared=real(yy,real32))
  call require(d(1,1)==2,'float32 norm hints are validated then ignored')
  d=euclidean_distances(x,y,squared=.true.,x_norm_squared=int(xx,int64),y_norm_squared=.true..and.[.true.,.true.,.true.])
  call require(d(1,1)==3,'integer and logical norm hints are numeric')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'caller CSR remains raw')
  d=euclidean_distances(za,zb,squared=.true.,x_norm_squared=[-0._dp],y_norm_squared=[-0._dp,-0._dp])
  call require(all(.not.ieee_is_negative(d)),'Euclidean clipping replaces negative signed zero')
  x%n_cols=1000000000;y%n_cols=x%n_cols
  x%indices=[1000000000,1,1000000000,7];y%indices=[1,7]
  d=euclidean_distances(x,y,squared=.true.)
  call require(d(1,1)==2.and.d(2,2)==4,'billion-feature raw Euclidean distances')
  x=csr_from_arrays(1,3,[1,3],[1,1],[1.e308_dp,1.e308_dp]);y=x
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  d=euclidean_distances(x,y)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.new_modes),'Euclidean IEEE state is preserved')
  call require(ieee_is_nan(d(1,1)),'cross overflow retains source NaN')
  d=euclidean_distances(x);call require(d(1,1)==0,'self overflow diagonal is forced to zero')
  print *, 'Raw Euclidean CSR and billion-feature distance passed'
end program
