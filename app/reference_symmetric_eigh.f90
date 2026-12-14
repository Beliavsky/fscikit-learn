program reference_symmetric_eigh
  use sklearn_common,only:dp
  use sklearn_symmetric_eigh,only:symmetric_eigh
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp),allocatable::a(:,:),original(:,:),values(:),vectors(:,:)
  logical::flags_before(5),flags_after(5),halt_before(5),halt_after(5)
  integer::n,i
  read(*,*)n;allocate(a(n,n))
  do i=1,n;read(*,*)a(i,:);end do
  original=a
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halt_before)
  call symmetric_eigh(a,values,vectors)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halt_after)
  call emit('values',reshape(values,[1,n]));call emit('vectors',vectors)
  call emit('preserved',reshape(real([merge(1,0,all(a==original)),merge(1,0,all(flags_before.eqv.flags_after)), &
    merge(1,0,all(halt_before.eqv.halt_after))],dp),[1,3]))
contains
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
