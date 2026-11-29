program count_nonzero_example
  use sklearn,only:count_nonzero,csr_matrix,csr_from_arrays,dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(csr_matrix)::x
  class(*),allocatable::total,rows(:)
  x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[0._dp,4._dp,6._dp])
  call count_nonzero(x,total)
  select type(total)
  type is(integer(int64));print *,'Stored entries:',total
  end select
  call count_nonzero(x,rows,axis=1,sample_weight=[2._dp,3._dp])
  select type(rows)
  type is(real(dp));print *,'Weighted row counts:',rows
  end select
end program
