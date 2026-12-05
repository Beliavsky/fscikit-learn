! sklearn 1.6.1 utils/sparsefuncs.py inplace_swap_row[_csr/_csc] and
! inplace_swap_column (BSD). Native storage/one-based adapters are MIT.
module sklearn_sparse_permutations
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,validate_compressed_storage
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc
  interface inplace_swap_row
    module procedure inplace_swap_row_csr,inplace_swap_row_csc
  end interface
  interface inplace_swap_column
    module procedure swap_column_csr,swap_column_csc
  end interface
contains
  integer function checked_index(index,extent)result(value)
    integer,intent(in)::index,extent
    value=index
    if(value<0)value=value+extent+1
    call require(value>=1.and.value<=extent,'sparse swap index is outside its axis')
  end function

  subroutine swap_indices(indices,m,n)
    integer,intent(inout)::indices(:)
    integer,intent(in)::m,n
    integer::k
    do k=1,size(indices)
      if(indices(k)==m)then
        indices(k)=n
      else if(indices(k)==n)then
        indices(k)=m
      end if
    end do
  end subroutine

  subroutine swap_segments(indptr,indices,data,m,n)
    integer,intent(inout)::indptr(:)
    integer,allocatable,intent(inout)::indices(:)
    real(dp),allocatable,intent(inout)::data(:)
    integer,intent(in)::m,n
    integer::a,b,first_start,first_stop,last_start,last_stop,nfirst,nlast
    a=min(m,n);b=max(m,n)
    first_start=indptr(a);first_stop=indptr(a+1);last_start=indptr(b);last_stop=indptr(b+1)
    nfirst=first_stop-first_start;nlast=last_stop-last_start
    if(a==b)call require(int(size(indices),int64)+nfirst<int(huge(1),int64),'sparse self-swap capacity exceeds native index range')
    if(nfirst/=nlast)then
      indptr(a+2:b-1)=indptr(a+2:b-1)+nlast-nfirst
      indptr(a+1)=first_start+nlast;indptr(b)=last_stop-nfirst
    end if
    ! Source deliberately has no equal-index shortcut: for m==n its row is
    ! inserted twice, with the original indptr and unused trailing capacity.
    indices=[indices(:first_start-1),indices(last_start:last_stop-1), &
      indices(first_stop:last_start-1),indices(first_start:first_stop-1),indices(last_stop:)]
    data=[data(:first_start-1),data(last_start:last_stop-1), &
      data(first_stop:last_start-1),data(first_start:first_stop-1),data(last_stop:)]
  end subroutine

  subroutine inplace_swap_row_csr(x,m,n)
    type(csr_matrix),intent(inout)::x
    integer,intent(in)::m,n
    integer::a,b
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    a=checked_index(m,x%n_rows);b=checked_index(n,x%n_rows)
    call swap_segments(x%indptr,x%indices,x%data,a,b)
  end subroutine

  subroutine inplace_swap_row_csc(x,m,n)
    type(csc_matrix),intent(inout)::x
    integer,intent(in)::m,n
    integer::a,b
    call x%validate();a=checked_index(m,x%n_rows);b=checked_index(n,x%n_rows)
    call swap_indices(x%indices,a,b)
  end subroutine

  subroutine swap_column_csr(x,m,n)
    type(csr_matrix),intent(inout)::x
    integer,intent(in)::m,n
    integer::a,b
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    a=checked_index(m,x%n_cols);b=checked_index(n,x%n_cols)
    call swap_indices(x%indices,a,b)
  end subroutine

  subroutine swap_column_csc(x,m,n)
    type(csc_matrix),intent(inout)::x
    integer,intent(in)::m,n
    integer::a,b
    call x%validate();a=checked_index(m,x%n_cols);b=checked_index(n,x%n_cols)
    call swap_segments(x%indptr,x%indices,x%data,a,b)
  end subroutine
end module
