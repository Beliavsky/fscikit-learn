program test_extmath_sign_density
  use sklearn_numeric_extmath,only:svd_flip,density
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_negative
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::u(3,2),v(2,3),product(3,3),zero(2,1),row(1,2),nan,inf,value
  real(dp),allocatable::ub(:,:),vb(:,:),empty(:,:)
  type(csr_matrix)::csr
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),modes_before(size(ieee_all)),modes_after(size(ieee_all))
  type(ieee_status_type)::status
  u(:,1)=[-.8_dp,-.6_dp,0._dp];u(:,2)=[.6_dp,-.8_dp,0._dp]
  v(1,:)=[-1._dp,0._dp,0._dp];v(2,:)=[0._dp,1._dp,0._dp];product=matmul(u,v)
  allocate(ub(6,4),vb(4,6));ub=-999;vb=-999
  ub(1:6:2,1:4:2)=u;vb(1:4:2,1:6:2)=v
  call svd_flip(u,v)
  call require(u(1,1)>0.and.u(2,2)>0.and.all(matmul(u,v)==product),'orientation and product invariance')
  call svd_flip(ub(1:6:2,1:4:2),vb(1:4:2,1:6:2))
  call require(all(ub(1:6:2,1:4:2)==u).and.all(vb(1:4:2,1:6:2)==v),'strided sign correction')
  call require(all(ub(2:6:2,:)==-999).and.all(vb(2:4:2,:)==-999),'unselected storage preserved')
  row(1,:)=[-2._dp,2._dp];call svd_flip(v=row,u_based_decision=.false.)
  call require(all(row(1,:)==[2._dp,-2._dp]),'first maximum tie and V-only input')
  zero(:,1)=[-0._dp,0._dp];row(1,:)=[-3._dp,4._dp];call svd_flip(zero,row)
  call require(ieee_is_negative(zero(1,1)).and.ieee_is_negative(row(1,1)), 'zero sign multiplication preserves signs')
  allocate(empty(3,0));call svd_flip(u=empty)
  deallocate(empty);allocate(empty(0,3));call svd_flip(v=empty,u_based_decision=.false.)
  call require(density()==0.and.density(0._dp)==0.and.density(1._dp)==1,'None and scalar density')
  call require(density([0_int8,1_int8])==.5_dp.and.density([0_int16,1_int16])==.5_dp,'narrow integer density')
  call require(density([0_int64,huge(0_int64)])==.5_dp.and.density([.false.,.true.])==.5_dp,'wide integer/logical density')
  call require(density([0._real32,1._real32])==.5_dp,'single precision density')
  call require(density([(0._dp,0._dp),(0._dp,1._dp)])==.5_dp,'complex density')
  call require(density(reshape([0._dp,1._dp,0._dp,2._dp],[1,2,2]))==.5_dp,'tensor density')
  csr=csr_from_arrays(1,1,[1,4],[1,1,1],[0._dp,0._dp,0._dp])
  call require(density(csr)==3,'stored zeros/duplicates can produce density above one')
  call require(all(csr%data==0).and.csr%nnz()==3,'density does not canonicalize CSR')
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,modes_before)
  zero=0;row=inf;call svd_flip(zero,row)
  zero(:,1)=[nan,inf];row(1,:)=[inf,0._dp];call svd_flip(zero,row)
  value=density([nan,inf,0._dp])
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,modes_after)
  call require(all(flags_before.eqv.flags_after).and.all(modes_before.eqv.modes_after),'complete IEEE state restored')
  call require(all(ieee_is_nan(zero)).and.all(ieee_is_nan(row)).and.value==2._dp/3,'NaN sign and density')
  call ieee_set_status(status)
  print *,'SVD signs, optional factors, strided storage, typed density and IEEE state: PASS'
end program
