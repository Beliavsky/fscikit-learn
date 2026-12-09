program reference_batches_driver
  use sklearn_batches,only:index_slice,gen_batches,gen_even_slices
  implicit none
  type(index_slice),allocatable :: slices(:)
  integer :: mode,n,b,option,has_option,ios,i
  do
    read(*,*,iostat=ios) mode,n,b,has_option,option
    if(ios<0) exit
    if(ios/=0) error stop 'invalid input frame'
    select case(mode)
    case(1)
      if(has_option==1) then
        slices=gen_batches(n,b,option)
      else
        slices=gen_batches(n,b)
      endif
    case(2)
      if(has_option==1) then
        slices=gen_even_slices(n,b,option)
      else
        slices=gen_even_slices(n,b)
      endif
    case default
      error stop 'invalid mode'
    end select
    write(*,'(i0)') size(slices)
    do i=1,size(slices)
      write(*,'(i0,1x,i0)') slices(i)%first,slices(i)%last
    enddo
  enddo
end program
