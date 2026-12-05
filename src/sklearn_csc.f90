! Native owned CSC storage and compressed-prefix adapters (original MIT code).
! Layout/conversion semantics follow the existing attributed SciPy CSR/CSC API.
module sklearn_csc
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_ieee_math,only:ieee_difference
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  private
  public::csc_matrix,csc_from_arrays,csc_from_dense,csc_from_csr,csr_from_csc,csr_active_prefix
  public::validate_compressed_storage
  type::csc_matrix
    integer::n_rows=0,n_cols=0
    integer,allocatable::indptr(:),indices(:)
    real(dp),allocatable::data(:)
  contains
    procedure::validate=>csc_validate
    procedure::nnz=>csc_nnz
    procedure::to_dense=>csc_dense
  end type
contains
  subroutine validate_compressed_storage(outer,inner,indptr,indices,data)
    integer,intent(in)::outer,inner
    integer,allocatable,intent(in)::indptr(:),indices(:)
    real(dp),allocatable,intent(in)::data(:)
    call require(outer>=0.and.outer<huge(1).and.inner>=0,'invalid compressed sparse shape')
    call require(allocated(indptr).and.allocated(indices).and.allocated(data),'compressed sparse arrays are unallocated')
    call require(size(data,kind=int64)<int(huge(1),int64),'compressed sparse storage exceeds native index range')
    call require(size(indices)==size(data),'compressed sparse data/index lengths differ')
    call require(size(indptr)==outer+1,'compressed sparse pointer length mismatch')
    call require(indptr(1)==1,'compressed sparse first pointer must be one')
    call require(all(indptr>=1).and.all(indptr<=size(data)+1),'compressed sparse pointers are out of bounds')
    call require(all(indptr(2:)>=indptr(:outer)),'compressed sparse pointers must be nondecreasing')
    call require(all(indices>=1).and.all(indices<=inner),'compressed sparse index is out of bounds')
  end subroutine

  subroutine csc_validate(self)
    class(csc_matrix),intent(in)::self
    call validate_compressed_storage(self%n_cols,self%n_rows,self%indptr,self%indices,self%data)
  end subroutine

  integer function csc_nnz(self)result(count)
    class(csc_matrix),intent(in)::self
    count=0;if(allocated(self%data))count=size(self%data)
    if(allocated(self%indptr))then
      if(self%n_cols>=0.and.self%n_cols<huge(1))then
        if(size(self%indptr)==self%n_cols+1)count=self%indptr(self%n_cols+1)-1
      end if
    end if
  end function

  function csc_from_arrays(n_rows,n_cols,indptr,indices,data)result(matrix)
    integer,intent(in)::n_rows,n_cols,indptr(:),indices(:)
    real(dp),intent(in)::data(:)
    type(csc_matrix)::matrix
    matrix%n_rows=n_rows;matrix%n_cols=n_cols
    matrix%indptr=indptr;matrix%indices=indices;matrix%data=data;call matrix%validate()
  end function

  function csc_from_dense(values,store_zeros)result(matrix)
    real(dp),intent(in)::values(:,:)
    logical,optional,intent(in)::store_zeros
    type(csc_matrix)::matrix
    logical::keep,stored
    integer::i,j,count,k
    call require(size(values,2)<huge(1),'CSC dense column count exceeds native index range')
    call require(int(size(values,1),int64)*size(values,2)<int(huge(1),int64),'CSC dense conversion exceeds native index range')
    keep=.false.;if(present(store_zeros))keep=store_zeros
    matrix%n_rows=size(values,1);matrix%n_cols=size(values,2);count=0
    do j=1,matrix%n_cols
      do i=1,matrix%n_rows
        stored=ieee_is_nan(values(i,j));if(.not.stored)stored=values(i,j)/=0
        if(keep.or.stored)count=count+1
      end do
    end do
    allocate(matrix%indptr(matrix%n_cols+1),matrix%indices(count),matrix%data(count));matrix%indptr(1)=1;k=1
    do j=1,matrix%n_cols
      do i=1,matrix%n_rows
        stored=ieee_is_nan(values(i,j));if(.not.stored)stored=values(i,j)/=0
        if(.not.keep.and..not.stored)cycle
        matrix%indices(k)=i;matrix%data(k)=values(i,j);k=k+1
      end do
      matrix%indptr(j+1)=k
    end do
  end function

  function csc_dense(self)result(values)
    class(csc_matrix),intent(in)::self
    real(dp),allocatable::values(:,:)
    integer::j,k
    call self%validate();allocate(values(self%n_rows,self%n_cols));values=0
    do j=1,self%n_cols
      do k=self%indptr(j),self%indptr(j+1)-1
        values(self%indices(k),j)=ieee_difference(values(self%indices(k),j),-self%data(k))
      end do
    end do
  end function

  function csr_active_prefix(x)result(matrix)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::matrix
    integer::count
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    count=x%indptr(x%n_rows+1)-1
    matrix%n_rows=x%n_rows;matrix%n_cols=x%n_cols;matrix%indptr=x%indptr
    matrix%indices=x%indices(:count);matrix%data=x%data(:count)
    call matrix%validate()
  end function

  function csc_from_csr(x)result(matrix)
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::matrix
    integer,allocatable::cursor(:)
    integer::i,j,k,dest,count
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(x%n_cols<huge(1),'CSC column count exceeds native index range')
    count=x%indptr(x%n_rows+1)-1;matrix%n_rows=x%n_rows;matrix%n_cols=x%n_cols
    allocate(matrix%indptr(x%n_cols+1),matrix%indices(count),matrix%data(count),cursor(x%n_cols))
    matrix%indptr=0
    do k=1,count
      j=x%indices(k);matrix%indptr(j+1)=matrix%indptr(j+1)+1
    end do
    matrix%indptr(1)=1
    do j=1,x%n_cols
      matrix%indptr(j+1)=matrix%indptr(j+1)+matrix%indptr(j)
    end do
    cursor=matrix%indptr(:x%n_cols)
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(k);dest=cursor(j);cursor(j)=dest+1
        matrix%indices(dest)=i;matrix%data(dest)=x%data(k)
      end do
    end do
  end function

  function csr_from_csc(x)result(matrix)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::matrix
    integer,allocatable::cursor(:)
    integer::i,j,k,dest,count
    call x%validate();call require(x%n_rows<huge(1),'CSR row count exceeds native index range')
    count=x%indptr(x%n_cols+1)-1;matrix%n_rows=x%n_rows;matrix%n_cols=x%n_cols
    allocate(matrix%indptr(x%n_rows+1),matrix%indices(count),matrix%data(count),cursor(x%n_rows))
    matrix%indptr=0
    do k=1,count
      i=x%indices(k);matrix%indptr(i+1)=matrix%indptr(i+1)+1
    end do
    matrix%indptr(1)=1
    do i=1,x%n_rows
      matrix%indptr(i+1)=matrix%indptr(i+1)+matrix%indptr(i)
    end do
    cursor=matrix%indptr(:x%n_rows)
    do j=1,x%n_cols
      do k=x%indptr(j),x%indptr(j+1)-1
        i=x%indices(k);dest=cursor(i);cursor(i)=dest+1
        matrix%indices(dest)=j;matrix%data(dest)=x%data(k)
      end do
    end do
  end function
end module
