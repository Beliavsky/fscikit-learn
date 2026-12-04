program test_arpack_shift
  use sklearn_common,only:dp,require
  use sklearn_arpack,only:symmetric_arpack
  use,intrinsic::ieee_exceptions
  implicit none
  integer,parameter::n=80,k=4
  real(dp)::diagonal(n),initial(n),shift,expected(k),residual(n)
  real(dp),allocatable::values(:),vectors(:,:)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  integer::i,info
  do i=1,n
    diagonal(i)=real(i,dp);initial(i)=sin(real(i,dp))
  end do
  shift=40.5_dp;expected=[39._dp,40._dp,41._dp,42._dp]
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call symmetric_arpack(n,k,inverse,initial,values,vectors,0._dp,info,sigma=shift)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(info==0,'shift-invert ARPACK converges')
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'shift-invert preserves IEEE state')
  call require(maxval(abs(values-expected))<1.e-11_dp,'shift-invert returns original eigenvalues nearest sigma')
  do i=1,k
    residual=diagonal*vectors(:,i)-values(i)*vectors(:,i)
    call require(maxval(abs(residual))<1.e-10_dp,'shift-invert independent original eigenpair residual')
  end do
  diagonal=-diagonal;shift=1;expected=[-4._dp,-3._dp,-2._dp,-1._dp]
  call symmetric_arpack(n,k,inverse,initial,values,vectors,1.e-12_dp,info,sigma=shift)
  call require(info==0.and.maxval(abs(values-expected))<1.e-10_dp,'spectral negative-Laplacian shift convention')
  print *,'ARPACK normal shift-invert extraction and original residuals: PASS'
contains
  subroutine inverse(x,y)
    real(dp),intent(in)::x(:)
    real(dp),intent(out)::y(:)
    y=x/(diagonal-shift)
  end subroutine
end program
