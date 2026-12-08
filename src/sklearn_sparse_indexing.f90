! SciPy 1.15.3 CSR minor fancy indexing; retained BSD notices apply.
! Native binary-search adaptation avoids a feature-width-sized mapping array.
module sklearn_sparse_indexing
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_numpy_ordering,only:numpy_argsort
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 private
 public::csr_columns
contains
  integer function column_bound(keys,value,upper)result(a)
    integer,intent(in)::keys(:),value
    logical,intent(in)::upper
    integer::b,m
    a=1;b=size(keys)+1
    do while(a<b)
      m=a+(b-a)/2
      if(keys(m)<value.or.(upper.and.keys(m)==value))then
        a=m+1
      else
        b=m
      end if
    end do
  end function
  function csr_columns(x,columns,context)result(z)
    ! SciPy CSR minor fancy indexing: input-node order, then NumPy argsort ties.
    ! Default-integer keys are exactly represented by the shared real64 sorter.
    type(csr_matrix),intent(in)::x
    integer,intent(in)::columns(:)
    character(*),optional,intent(in)::context
    character(:),allocatable::label
    type(csr_matrix)::z
    integer,allocatable::order(:),keys(:)
    integer(int64)::stored
    integer::i,j,k,a,b,used
    label='CSR';if(present(context))label=context
    call x%validate()
    call require(all(columns>=1).and.all(columns<=x%n_cols),label//' column index out of bounds')
    order=numpy_argsort(real(columns,dp));keys=columns(order);stored=0
    do k=1,x%nnz()
      a=column_bound(keys,x%indices(k),.false.)
      b=column_bound(keys,x%indices(k),.true.)
      stored=stored+b-a
    end do
    call require(stored<int(huge(1),int64),label//' gathered count exceeds integer range')
    z%n_rows=x%n_rows;z%n_cols=size(columns)
    allocate(z%indptr(z%n_rows+1),z%indices(int(stored)),z%data(int(stored)))
    used=0;z%indptr(1)=1
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        a=column_bound(keys,x%indices(k),.false.)
        b=column_bound(keys,x%indices(k),.true.)
        do j=a,b-1
          used=used+1;z%indices(used)=order(j);z%data(used)=x%data(k)
        end do
      end do
      z%indptr(i+1)=used+1
    end do
    call z%validate()
  end function
end module
