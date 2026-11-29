program test_numeric_extmath
  use sklearn_numeric_extmath,only:row_norms,squared_norm,softmax,softmax_inplace
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_quiet_nan,ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::x(2,3),copy(2,3),inf,nan
  real(dp),allocatable::v(:),y(:,:),empty(:,:),slice(:,:)
  type(csr_matrix)::csr
  type(ieee_status_type)::status
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),modes_before(size(ieee_all)),modes_after(size(ieee_all))
  x(1,:)=[3._dp,4._dp,0._dp];x(2,:)=[0._dp,0._dp,12._dp]
  v=row_norms(x);call require(all(v==[5,12]),'dense row lengths')
  v=row_norms(x,.true.);call require(all(v==[25,144]),'dense row squares')
  v=row_norms(x(:,1:3:2));call require(all(v==[3,12]),'noncontiguous row reduction')
  v=[3._dp,99._dp,4._dp,99._dp]
  call require(squared_norm(v(1:4:2))==25,'noncontiguous vector reduction')
  call require(squared_norm(x)==169,'Frobenius squared norm')
  call require(squared_norm(-3._dp)==9.and.squared_norm([3._dp,4._dp])==25,'scalar and vector norm')
  call require(squared_norm(reshape(x,[1,2,3]))==169,'tensor norm')
  csr=csr_from_arrays(2,9,[1,4,4],[5,5,1],[3._dp,-4._dp,0._dp])
  v=row_norms(csr,.true.);call require(all(v==[25,0]),'stored duplicates are squared independently')
  allocate(empty(3,0));v=row_norms(empty);call require(all(v==0),'empty norm reduction')
  call require(squared_norm(empty)==0,'empty Frobenius norm')
  deallocate(empty);allocate(empty(0,3));y=softmax(empty)
  call require(all(shape(y)==[0,3]),'softmax empty rows')
  x(1,:)=[1000._dp,1001._dp,1002._dp];x(2,:)=[-1000._dp,-1001._dp,-1002._dp];copy=x
  y=softmax(x);call require(all(x==copy),'softmax owns output and preserves input')
  call require(maxval(abs(sum(y,dim=2)-1))<3.e-16_dp,'softmax row normalization')
  call softmax_inplace(x);call require(all(x==y),'copy=False storage adapter')
  allocate(slice(4,6));slice=-999;slice(1:4:2,1:6:2)=copy
  call softmax_inplace(slice(1:4:2,1:6:2))
  call require(all(slice(1:4:2,1:6:2)==y).and.all(slice(2:4:2,:)==-999),'noncontiguous in-place view')
  inf=ieee_value(0._dp,ieee_positive_inf);nan=ieee_value(0._dp,ieee_quiet_nan)
  call ieee_get_status(status)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,modes_before)
  x(1,:)=[inf,0._dp,-inf];x(2,:)=[nan,2._dp,1._dp]
  y=softmax(x);v=row_norms(x);inf=squared_norm([huge(1._dp),tiny(1._dp)])
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,modes_after)
  call require(all(flags_before.eqv.flags_after).and.all(modes_before.eqv.modes_after),'complete IEEE state restored')
  call require(all(ieee_is_nan(y)),'Source nonfinite row softmax')
  call require(.not.ieee_is_finite(v(1)).and.ieee_is_nan(v(2)).and..not.ieee_is_finite(inf),'norm nonfinite values')
  call ieee_set_status(status)
  print *,'norms, stored CSR entries, softmax ownership/views and IEEE state: PASS'
end program
