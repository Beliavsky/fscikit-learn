program test_arpack
  use sklearn_common,only:dp,require
  use sklearn_arpack,only:symmetric_arpack
  use,intrinsic::ieee_exceptions
  implicit none
  integer,parameter::n=80,k=3
  real(dp)::initial(n),diagonal(n),residual(n),expected(k)
  real(dp),allocatable::values(:),vectors(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
  integer::i,info,iterations,applications
  do i=1,n
    initial(i)=sin(real(i,dp));diagonal(i)=real(i,dp)
  end do
  expected=[78._dp,79._dp,80._dp]
  call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
  call symmetric_arpack(n,k,multiply,initial,values,vectors,0._dp,info,iterations,applications)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(info==0,'symmetric ARPACK converges')
  call require(all(before.eqv.after).and.all(modes.eqv.after_modes),'ARPACK preserves caller IEEE state')
  call require(maxval(abs(values-expected))<2.e-12_dp,'ARPACK largest diagonal eigenvalues')
  do i=1,k
    residual=diagonal*vectors(:,i)-values(i)*vectors(:,i)
    call require(sqrt(sum(residual**2))<3.e-12_dp,'ARPACK independent eigenvector residual')
  end do
  call require(iterations>1.and.applications>20,'ARPACK exercises restarted iterations')
  diagonal=0
  call symmetric_arpack(n,k,multiply,initial,values,vectors,0._dp,info)
  call require(info==-9,'ARPACK zero-operator starting-residual failure retained')
  diagonal=[(real(i,dp),i=1,n)]
  call symmetric_arpack(n,k,multiply,initial,values,vectors,1.e-10_dp,info)
  call require(info==0.and.maxval(abs(values-expected))<2.e-9_dp,'ARPACK restarts cleanly after failure')
  diagonal(1)=-500
  call symmetric_arpack(n,k,multiply,initial,values,vectors,0._dp,info,selection='LA')
  call require(info==0.and.maxval(abs(values-expected))<3.e-12_dp,'ARPACK largest algebraic selection')
  call symmetric_arpack(n,k,multiply,initial,values,vectors,0._dp,info,max_iter=1)
  call require(info==1,'ARPACK explicit iteration limit retains nonconvergence')
  call symmetric_arpack(n,k,multiply,initial,values,vectors,0._dp,info,selection='LA',max_iter=800)
  call require(info==0.and.maxval(abs(values-expected))<3.e-12_dp,'ARPACK recovers after iteration limit')
  print *,'Namespaced symmetric ARPACK: PASS'
contains
  subroutine multiply(x,y)
    real(dp),intent(in)::x(:)
    real(dp),intent(out)::y(:)
    y=diagonal*x
  end subroutine
end program
