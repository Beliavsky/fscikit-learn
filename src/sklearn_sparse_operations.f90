! sklearn 1.6.1 utils/sparsefuncs.py and fixes.py; SciPy sparse reductions.
! Retained sklearn BSD-3-Clause terms: LICENSES/scikit-learn-COPYING.
! Native CSR storage/typed scale adapters and IEEE isolation are MIT.
module sklearn_sparse_operations
  use sklearn_sparse_medians,only:csc_median_axis_0
  use sklearn_sparse_permutations,only:inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use sklearn_libsvm_sparse,only:svm_sorted
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::csc_median_axis_0
  public::inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc
  public::min_max_axis,inplace_column_scale,inplace_row_scale,inplace_csr_column_scale,inplace_csr_row_scale
  interface min_max_axis
    module procedure min_max_axis,csc_min_max_axis
  end interface
  interface inplace_column_scale
    module procedure column_scale,csc_column_scale
  end interface
  interface inplace_csr_column_scale
    module procedure column_scale
  end interface
  interface inplace_row_scale
    module procedure row_scale,csc_row_scale
  end interface
  interface inplace_csr_row_scale
    module procedure row_scale
  end interface
contains
  subroutine csc_min_max_axis(x,axis,mins,maxs,ignore_nan)
    type(csc_matrix),intent(inout)::x
    integer,intent(in)::axis
    real(dp),allocatable,intent(out)::mins(:),maxs(:)
    logical,optional,intent(in)::ignore_nan
    type(csr_matrix)::transposed
    type(ieee_status_type)::status
    integer::along,j,k,active
    logical::canonical,ignore,seen,has_nan
    real(dp)::value
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();along=axis;if(along<0)along=along+2
    call require(along==0.or.along==1,'sparse extrema axis must be zero or one')
    ! A CSC matrix is CSR storage for its transpose. Copy only the active
    ! prefix so existing strict CSR consumers never see unused capacity.
    active=x%nnz();transposed%n_rows=x%n_cols;transposed%n_cols=x%n_rows
    transposed%indptr=x%indptr;transposed%indices=x%indices(:active);transposed%data=x%data(:active)
    canonical=.true.
    if(along==0)then
      do j=1,x%n_cols
        do k=x%indptr(j)+1,x%indptr(j+1)-1
          if(x%indices(k)<=x%indices(k-1))canonical=.false.
        end do
      end do
    end if
    call min_max_axis(transposed,1-along,mins,maxs,ignore_nan)
    if(along==0.and.canonical.and.active<size(x%data))then
      ! SciPy _minor_reduce uses reduceat on the entire data array. Its last
      ! nonempty column therefore includes trailing capacity when the early
      ! canonical-format return in sum_duplicates has left that capacity.
      ignore=.false.;if(present(ignore_nan))ignore=ignore_nan
      do j=x%n_cols,1,-1
        if(x%indptr(j)==x%indptr(j+1))cycle
        seen=.false.;has_nan=.false.
        do k=x%indptr(j),size(x%data)
          value=x%data(k)
          if(ieee_is_nan(value))then
            has_nan=.true.;cycle
          end if
          if(.not.seen)then
            mins(j)=value;maxs(j)=value;seen=.true.
          else
            mins(j)=min(mins(j),value);maxs(j)=max(maxs(j),value)
          end if
        end do
        if(has_nan.and..not.ignore)then
          mins(j)=ieee_value(0._dp,ieee_quiet_nan);maxs(j)=mins(j)
        else
          if(x%indptr(j+1)-x%indptr(j)<x%n_rows)then
            if(.not.seen)then
              mins(j)=0;maxs(j)=0
            else
              mins(j)=min(mins(j),0._dp);maxs(j)=max(maxs(j),0._dp)
            end if
            seen=.true.
          end if
          if(.not.seen)then
            mins(j)=ieee_value(0._dp,ieee_quiet_nan);maxs(j)=mins(j)
          end if
        end if
        if(mins(j)==0)mins(j)=0
        if(maxs(j)==0)maxs(j)=0
        exit
      end do
    end if
    ! SciPy sum_duplicates mutates the input only for the major-axis route.
    ! Canonical input returns early and keeps its unused trailing capacity.
    ! Cached Python format flags are not part of owned native CSC storage.
    if(along==0.and..not.canonical)then
      x%indptr=transposed%indptr;x%indices=transposed%indices;x%data=transposed%data
    end if
    call ieee_set_status(status)
  end subroutine
  function canonical_rows(x)result(z)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    integer::i,k,first,last,dest,start
    z=svm_sorted(x);dest=1
    do i=1,x%n_rows
      first=z%indptr(i);last=z%indptr(i+1)-1;z%indptr(i)=dest;start=dest
      do k=first,last
        if(dest>start)then
          if(z%indices(dest-1)==z%indices(k))then
            z%data(dest-1)=z%data(dest-1)+z%data(k);cycle
          end if
        end if
        z%indices(dest)=z%indices(k);z%data(dest)=z%data(k);dest=dest+1
      end do
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function
  subroutine min_max_axis(x,axis,mins,maxs,ignore_nan)
    type(csr_matrix),intent(inout)::x
    integer,intent(in)::axis
    real(dp),allocatable,intent(out)::mins(:),maxs(:)
    logical,optional,intent(in)::ignore_nan
    type(csr_matrix)::z
    type(ieee_status_type)::status
    integer,allocatable::counts(:)
    logical,allocatable::seen(:),has_nan(:)
    logical::ignore
    integer::along,reduced,retained,i,j,k
    real(dp)::value
    call x%validate();along=axis;if(along<0)along=along+2
    call require(along==0.or.along==1,'sparse extrema axis must be zero or one')
    reduced=x%n_rows;retained=x%n_cols
    if(along==1)then
      reduced=x%n_cols;retained=x%n_rows
    end if
    call require(reduced>0,'sparse extrema cannot reduce a zero-size axis')
    call require(retained<huge(0),'sparse extrema output exceeds native index range')
    ignore=.false.;if(present(ignore_nan))ignore=ignore_nan
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(along==0)then
      ! CSR->CSC is stable within each row/column coordinate. Its duplicate
      ! sums preserve the original stored order, unlike sorting a CSR row.
      z=sorted_sparse(x,.true.)
    else
      z=canonical_rows(x);x=z
    end if
    allocate(mins(retained),maxs(retained),counts(retained),seen(retained),has_nan(retained))
    mins=0;maxs=0;counts=0;seen=.false.;has_nan=.false.
    do i=1,z%n_rows
      do k=z%indptr(i),z%indptr(i+1)-1
        j=z%indices(k);if(along==1)j=i
        counts(j)=counts(j)+1;value=z%data(k)
        if(ieee_is_nan(value))then
          has_nan(j)=.true.;cycle
        end if
        if(.not.seen(j))then
          mins(j)=value;maxs(j)=value;seen(j)=.true.
        else
          mins(j)=min(mins(j),value);maxs(j)=max(maxs(j),value)
        end if
      end do
    end do
    do j=1,retained
      if(has_nan(j).and..not.ignore)then
        mins(j)=ieee_value(0._dp,ieee_quiet_nan);maxs(j)=mins(j)
      else
        if(counts(j)<reduced)then
          if(.not.seen(j))then
            mins(j)=0;maxs(j)=0
          else
            mins(j)=min(mins(j),0._dp);maxs(j)=max(maxs(j),0._dp)
          end if
          seen(j)=.true.
        end if
        if(.not.seen(j))then
          mins(j)=ieee_value(0._dp,ieee_quiet_nan);maxs(j)=mins(j)
        end if
      end if
      ! SciPy drops zero extrema in its sparse intermediate, whose dense
      ! conversion fills +0 regardless of the sign of a stored zero.
      if(mins(j)==0)mins(j)=0
      if(maxs(j)==0)maxs(j)=0
    end do
    call ieee_set_status(status)
  end subroutine
  subroutine scale_type(scale)
    class(*),intent(in)::scale(:)
    select type(scale)
    type is(real(dp))
    type is(real(real32))
    type is(integer)
    type is(integer(int64))
    type is(integer(int8))
    type is(integer(int16))
    type is(logical)
    class default;call require(.false.,'sparse scale dtype cannot cast into real64 data')
    end select
  end subroutine
  elemental real(dp) function factor(value)result(y)
    class(*),intent(in)::value
    select type(value)
    type is(real(dp));y=value
    type is(real(real32));y=real(value,dp)
    type is(integer);y=real(value,dp)
    type is(integer(int64));y=real(value,dp)
    type is(integer(int8));y=real(value,dp)
    type is(integer(int16));y=real(value,dp)
    type is(logical);y=real(merge(1,0,value),dp)
    class default;y=0
    end select
  end function
  subroutine column_scale(x,scale)
    type(csr_matrix),intent(inout)::x
    class(*),intent(in)::scale(:)
    type(ieee_status_type)::status
    integer::k
    call x%validate()
    call require(size(scale,kind=int64)==int(x%n_cols,int64),'sparse column scale length mismatch')
    call scale_type(scale)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do k=1,x%nnz()
      x%data(k)=x%data(k)*factor(scale(x%indices(k)))
    end do
    call ieee_set_status(status)
  end subroutine
  subroutine row_scale(x,scale)
    type(csr_matrix),intent(inout)::x
    class(*),intent(in)::scale(:)
    type(ieee_status_type)::status
    integer::i,k
    call x%validate()
    call require(size(scale,kind=int64)==int(x%n_rows,int64),'sparse row scale length mismatch')
    call scale_type(scale)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        x%data(k)=x%data(k)*factor(scale(i))
      end do
    end do
    call ieee_set_status(status)
  end subroutine
  subroutine csc_column_scale(x,scale)
    type(csc_matrix),intent(inout)::x
    class(*),intent(in)::scale(:)
    type(ieee_status_type)::status
    integer::j,k
    call x%validate()
    call require(size(scale,kind=int64)==int(x%n_cols,int64),'CSC column scale length mismatch')
    call scale_type(scale)
    ! Source scales X.T. SciPy prunes that CSR view; if fewer than half
    ! (integer division) of the owned data slots are active it copies instead
    ! of sharing, so the original CSC data are unchanged.
    if(int(x%nnz(),int64)<size(x%data,kind=int64)/2)return
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do j=1,x%n_cols
      do k=x%indptr(j),x%indptr(j+1)-1
        x%data(k)=x%data(k)*factor(scale(j))
      end do
    end do
    call ieee_set_status(status)
  end subroutine
  subroutine csc_row_scale(x,scale)
    type(csc_matrix),intent(inout)::x
    class(*),intent(in)::scale(:)
    type(ieee_status_type)::status
    integer::k
    call x%validate()
    call require(size(scale,kind=int64)==int(x%n_rows,int64),'CSC row scale length mismatch')
    call scale_type(scale)
    if(int(x%nnz(),int64)<size(x%data,kind=int64)/2)return
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do k=1,x%nnz()
      x%data(k)=x%data(k)*factor(scale(x%indices(k)))
    end do
    call ieee_set_status(status)
  end subroutine
end module
