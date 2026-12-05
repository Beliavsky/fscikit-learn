! sklearn 1.6.1 utils/sparsefuncs.py csc_median_axis_0 / _get_median (BSD).
! Owned CSC, rank adapters and IEEE-state isolation are original MIT code.
module sklearn_sparse_medians
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_numpy_value_sort,only:numpy_value_sort
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::csc_median_axis_0
contains
  function csc_median_axis_0(x)result(median)
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::median(:),buffer(:)
    type(ieee_status_type)::status
    integer::j,first,last,nnegative,nzeros,middle
    call x%validate()
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(median(x%n_cols));median=ieee_value(0._dp,ieee_quiet_nan)
    middle=x%n_rows/2
    do j=1,x%n_cols
      if(x%n_rows==0)cycle
      first=x%indptr(j);last=x%indptr(j+1)-1
      buffer=x%data(first:last)
      nnegative=count(buffer<0);nzeros=x%n_rows-size(buffer)
      call numpy_value_sort(buffer)
      if(mod(x%n_rows,2)==1)then
        median(j)=rank_value(middle)
      else
        ! Retain Source's direct central-value sum, including overflow and
        ! nonfinite results, rather than replacing it with a scaled average.
        median(j)=(rank_value(middle-1)+rank_value(middle))/2._dp
      end if
    end do
    call ieee_set_status(status)
  contains
    real(dp) function rank_value(rank)result(value)
      integer,intent(in)::rank
      if(rank<nnegative)then
        value=buffer(rank+1)
      else if(rank-nnegative<nzeros)then
        value=0._dp
      else
        value=buffer(rank-nzeros+1)
      end if
    end function
  end function
end module
