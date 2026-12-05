! sklearn 1.6.1 utils/extmath.py safe_sparse_dot (BSD-3-Clause).
! CSR multiplication adapts SciPy 1.15.3 sparse/sparsetools/csr.h (BSD-3-Clause),
! which credits Bank and Douglas's Sparse Matrix Multiplication Package (SMMP).
! Notices: LICENSES/scikit-learn-COPYING, LICENSES/scipy-sparsetools-BSD.
! Native rank/output adapters and quiet IEEE handling are MIT contributions.
module sklearn_sparse_dot
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr
  use sklearn_ieee_math,only:ieee_product,ieee_difference
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_fma
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::safe_sparse_dot
  interface safe_sparse_dot
    module procedure dense11,dense12,dense13,dense21,dense22,dense23,dense31,dense32,dense33
    module procedure csr_vector,csr_dense,csr_tensor,vector_csr,dense_csr,tensor_csr
    module procedure csr_csr,csr_csr_dense
    module procedure csc_vector,csc_dense,csc_tensor,vector_csc,dense_csc,tensor_csc
    module procedure csc_csc,csc_csr,csr_csc,csc_csc_dense,csc_csr_dense,csr_csc_dense
  end interface
contains
  function csc_transpose_prefix(x)result(t)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::t
    integer::active
    call x%validate();active=x%nnz()
    t%n_rows=x%n_cols;t%n_cols=x%n_rows;t%indptr=x%indptr
    t%indices=x%indices(:active);t%data=x%data(:active)
  end function
  subroutine csc_csc(a,b,out)
    type(csc_matrix),intent(in)::a,b
    type(csc_matrix),intent(out)::out
    type(csr_matrix)::at,bt,ct
    ! SciPy csc_matmat delegates to csr_matmat(B.T,A.T). Reversing the
    ! factors retains both arithmetic order and raw output index order.
    at=csc_transpose_prefix(a);bt=csc_transpose_prefix(b)
    call csr_csr(bt,at,ct)
    out%n_rows=ct%n_cols;out%n_cols=ct%n_rows
    out%indptr=ct%indptr;out%indices=ct%indices;out%data=ct%data
  end subroutine
  subroutine csc_csr(a,b,out)
    type(csc_matrix),intent(in)::a
    type(csr_matrix),intent(in)::b
    type(csc_matrix),intent(out)::out
    type(csc_matrix)::columns
    columns=csc_from_csr(b);call csc_csc(a,columns,out)
  end subroutine
  subroutine csr_csc(a,b,out)
    type(csr_matrix),intent(in)::a
    type(csc_matrix),intent(in)::b
    type(csr_matrix),intent(out)::out
    type(csr_matrix)::rows
    rows=csr_from_csc(b);call csr_csr(a,rows,out)
  end subroutine
  subroutine csc_csc_dense(a,b,out)
    type(csc_matrix),intent(in)::a
    type(csc_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:)
    type(csc_matrix)::product
    integer::count
    count=elements([a%n_rows,b%n_cols])
    call csc_csc(a,b,product);out=product%to_dense()
  end subroutine
  subroutine csc_csr_dense(a,b,out)
    type(csc_matrix),intent(in)::a
    type(csr_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:)
    type(csc_matrix)::product
    integer::count
    count=elements([a%n_rows,b%n_cols])
    call csc_csr(a,b,product);out=product%to_dense()
  end subroutine
  subroutine csr_csc_dense(a,b,out)
    type(csr_matrix),intent(in)::a
    type(csc_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:)
    type(csr_matrix)::product
    integer::count
    count=elements([a%n_rows,b%n_cols])
    call csr_csc(a,b,product);out=product%to_dense()
  end subroutine
  subroutine csc_vector(a,b,out)
    type(csc_matrix),intent(in)::a
    real(dp),intent(in)::b(:)
    real(dp),allocatable,intent(out)::out(:)
    type(csr_matrix)::rows
    rows=csr_from_csc(a);call csr_vector(rows,b,out)
  end subroutine
  subroutine csc_dense(a,b,out)
    type(csc_matrix),intent(in)::a
    real(dp),intent(in)::b(:,:)
    real(dp),allocatable,intent(out)::out(:,:)
    type(csr_matrix)::rows
    rows=csr_from_csc(a);call csr_dense(rows,b,out)
  end subroutine
  subroutine csc_tensor(a,b,out)
    type(csc_matrix),intent(in)::a
    real(dp),intent(in)::b(:,:,:)
    real(dp),allocatable,intent(out)::out(:,:,:)
    type(csr_matrix)::rows
    rows=csr_from_csc(a);call csr_tensor(rows,b,out)
  end subroutine
  function dense_csc_product(a,b)result(out)
    real(dp),intent(in)::a(:,:)
    type(csc_matrix),intent(in)::b
    real(dp),allocatable::out(:,:)
    integer::column,entry,i,count
    call b%validate()
    call require(size(a,2)==b%n_rows,'safe_sparse_dot contraction dimension mismatch')
    count=elements([size(a,1),b%n_cols]);allocate(out(size(a,1),b%n_cols));out=0
    ! dense @ CSC is evaluated as (CSC.T @ dense.T).T in Source. Retain
    ! each unsorted column's stored order; a CSR conversion would change it.
    do column=1,b%n_cols
      do entry=b%indptr(column),b%indptr(column+1)-1
        do i=1,size(a,1)
          out(i,column)=ieee_difference(out(i,column),-ieee_product(b%data(entry),a(i,b%indices(entry))))
        end do
      end do
    end do
  end function
  subroutine vector_csc(a,b,out)
    real(dp),intent(in)::a(:)
    type(csc_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:)
    out=reshape(dense_csc_product(reshape(a,[1,size(a)]),b),[b%n_cols])
  end subroutine
  subroutine dense_csc(a,b,out)
    real(dp),intent(in)::a(:,:)
    type(csc_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:)
    out=dense_csc_product(a,b)
  end subroutine
  subroutine tensor_csc(a,b,out)
    real(dp),intent(in)::a(:,:,:)
    type(csc_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:,:)
    call require(size(a,3)>0,'safe_sparse_dot sparse tensor zero contraction cannot be inferred')
    out=reshape(dense_csc_product(left_tensor(a),b),[size(a,1),size(a,2),b%n_cols])
  end subroutine
  integer function elements(dims) result(n)
    integer,intent(in)::dims(:)
    integer::i
    integer(int64)::total
    if(any(dims==0))then
      n=0;return
    end if
    total=1
    do i=1,size(dims)
      if(dims(i)==0)then
        n=0;return
      end if
      call require(total<=huge(0)/int(dims(i),int64),'safe_sparse_dot array exceeds native index range')
      total=total*dims(i)
    end do
    n=int(total)
  end function
  real(dp) function inner(a,b) result(value)
    real(dp),intent(in)::a(:),b(:)
    integer::i
    type(ieee_status_type)::status
    call require(size(a,kind=int64)==size(b,kind=int64),'safe_sparse_dot contraction dimension mismatch')
    call require(size(a,kind=int64)<=huge(0),'safe_sparse_dot array exceeds native index range')
    call ieee_get_status(status)
    call ieee_set_halting_mode(ieee_all,.false.)
    value=0
    do i=1,size(a)
      value=ieee_fma(a(i),b(i),value)
    end do
    call ieee_set_status(status)
  end function
  function dense_product(a,b) result(out)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp),allocatable::out(:,:)
    integer::i,j,count
    call require(size(a,2)==size(b,1),'safe_sparse_dot contraction dimension mismatch')
    count=elements([size(a,1),size(b,2)])
    allocate(out(size(a,1),size(b,2)))
    do j=1,size(b,2)
      do i=1,size(a,1)
        out(i,j)=inner(a(i,:),b(:,j))
      end do
    end do
  end function
  function left_tensor(a) result(out)
    real(dp),intent(in)::a(:,:,:)
    real(dp),allocatable::out(:,:)
    integer::rows,count
    count=elements(shape(a))
    ! The leading dimensions use Fortran order consistently with output reshape.
    rows=elements([size(a,1),size(a,2)])
    out=reshape(a,[rows,size(a,3)])
  end function
  function right_tensor(b) result(out)
    real(dp),intent(in)::b(:,:,:)
    real(dp),allocatable::out(:,:)
    integer::i,j,count,columns
    count=elements(shape(b));columns=elements([size(b,1),size(b,3)])
    allocate(out(size(b,2),columns))
    do j=1,size(b,3)
      do i=1,size(b,1)
        out(:,i+(j-1)*size(b,1))=b(i,:,j)
      end do
    end do
  end function
  function dense_csr_product(a,b) result(out)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix),intent(in)::b
    real(dp),allocatable::out(:,:)
    integer::i,j,e,count
    call b%validate()
    call require(size(a,2)==b%n_rows,'safe_sparse_dot contraction dimension mismatch')
    count=elements([size(a,1),b%n_cols]);allocate(out(size(a,1),b%n_cols));out=0
    do i=1,b%n_rows
      do e=b%indptr(i),b%indptr(i+1)-1
        do j=1,size(a,1)
          out(j,b%indices(e))=ieee_difference(out(j,b%indices(e)),-ieee_product(a(j,i),b%data(e)))
        end do
      end do
    end do
  end function
  subroutine csr_csr(a,b,out)
    type(csr_matrix),intent(in)::a,b
    type(csr_matrix),intent(out)::out
    integer,allocatable::next(:),columns(:)
    real(dp),allocatable::sums(:),values(:)
    integer(int64)::capacity
    integer::i,e,f,j,col,count,head,length,step,previous
    logical::keep
    call a%validate();call b%validate()
    call require(a%n_cols==b%n_rows,'safe_sparse_dot contraction dimension mismatch')
    allocate(next(b%n_cols));next=0;capacity=0
    ! Symbolic reachability bounds allocation, including paths through stored 0.
    do i=1,a%n_rows
      do e=a%indptr(i),a%indptr(i+1)-1
        j=a%indices(e)
        do f=b%indptr(j),b%indptr(j+1)-1
          col=b%indices(f)
          if(next(col)==i)cycle
          next(col)=i;capacity=capacity+1
          call require(capacity<huge(0),'safe_sparse_dot CSR output exceeds native index range')
        end do
      end do
    end do
    allocate(columns(int(capacity)),values(int(capacity)),sums(b%n_cols))
    next=-1;sums=0;count=0;out%n_rows=a%n_rows;out%n_cols=b%n_cols
    allocate(out%indptr(a%n_rows+1));out%indptr(1)=1
    do i=1,a%n_rows
      head=-2;length=0
      do e=a%indptr(i),a%indptr(i+1)-1
        j=a%indices(e)
        do f=b%indptr(j),b%indptr(j+1)-1
          col=b%indices(f)
          sums(col)=ieee_difference(sums(col),-ieee_product(a%data(e),b%data(f)))
          if(next(col)/=-1)cycle
          next(col)=head;head=col;length=length+1
        end do
      end do
      do step=1,length
        keep=ieee_is_nan(sums(head))
        if(.not.keep)keep=sums(head)/=0
        if(keep)then
          count=count+1;columns(count)=head;values(count)=sums(head)
        end if
        previous=head;head=next(head);next(previous)=-1;sums(previous)=0
      end do
      out%indptr(i+1)=count+1
    end do
    out%indices=columns(:count);out%data=values(:count)
  end subroutine
  subroutine csr_csr_dense(a,b,out)
    type(csr_matrix),intent(in)::a,b
    real(dp),allocatable,intent(out)::out(:,:)
    type(csr_matrix)::product
    integer::count
    call a%validate();call b%validate();count=elements([a%n_rows,b%n_cols])
    call csr_csr(a,b,product);out=product%to_dense()
  end subroutine
  subroutine dense11(a,b,out)
    real(dp),intent(in)::a(:),b(:)
    real(dp),intent(out)::out
    out=inner(a,b)
  end subroutine
  subroutine dense12(a,b,out)
    real(dp),intent(in)::a(:),b(:,:)
    real(dp),allocatable,intent(out)::out(:)
    out=reshape(dense_product(reshape(a,[1,size(a)]),b),[size(b,2)])
  end subroutine
  subroutine dense13(a,b,out)
    real(dp),intent(in)::a(:),b(:,:,:)
    real(dp),allocatable,intent(out)::out(:,:)
    out=reshape(dense_product(reshape(a,[1,size(a)]),right_tensor(b)),[size(b,1),size(b,3)])
  end subroutine
  subroutine dense21(a,b,out)
    real(dp),intent(in)::a(:,:),b(:)
    real(dp),allocatable,intent(out)::out(:)
    out=reshape(dense_product(a,reshape(b,[size(b),1])),[size(a,1)])
  end subroutine
  subroutine dense22(a,b,out)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp),allocatable,intent(out)::out(:,:)
    out=reshape(dense_product(a,b),[size(a,1),size(b,2)])
  end subroutine
  subroutine dense23(a,b,out)
    real(dp),intent(in)::a(:,:),b(:,:,:)
    real(dp),allocatable,intent(out)::out(:,:,:)
    out=reshape(dense_product(a,right_tensor(b)),[size(a,1),size(b,1),size(b,3)])
  end subroutine
  subroutine dense31(a,b,out)
    real(dp),intent(in)::a(:,:,:),b(:)
    real(dp),allocatable,intent(out)::out(:,:)
    out=reshape(dense_product(left_tensor(a),reshape(b,[size(b),1])),[size(a,1),size(a,2)])
  end subroutine
  subroutine dense32(a,b,out)
    real(dp),intent(in)::a(:,:,:),b(:,:)
    real(dp),allocatable,intent(out)::out(:,:,:)
    out=reshape(dense_product(left_tensor(a),b),[size(a,1),size(a,2),size(b,2)])
  end subroutine
  subroutine dense33(a,b,out)
    real(dp),intent(in)::a(:,:,:),b(:,:,:)
    real(dp),allocatable,intent(out)::out(:,:,:,:)
    out=reshape(dense_product(left_tensor(a),right_tensor(b)),[size(a,1),size(a,2),size(b,1),size(b,3)])
  end subroutine
  subroutine csr_vector(a,b,out)
    type(csr_matrix),intent(in)::a
    real(dp),intent(in)::b(:)
    real(dp),allocatable,intent(out)::out(:)
    real(dp),allocatable::product(:,:)
    integer::count
    call a%validate()
    count=elements([a%n_rows]);product=a%matmul(reshape(b,[size(b),1]))
    out=reshape(product,[a%n_rows])
  end subroutine
  subroutine vector_csr(a,b,out)
    real(dp),intent(in)::a(:)
    type(csr_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:)
    out=reshape(dense_csr_product(reshape(a,[1,size(a)]),b),[b%n_cols])
  end subroutine
  subroutine csr_dense(a,b,out)
    type(csr_matrix),intent(in)::a
    real(dp),intent(in)::b(:,:)
    real(dp),allocatable,intent(out)::out(:,:)
    real(dp),allocatable::product(:,:)
    integer::count
    call a%validate()
    count=elements([a%n_rows,size(b,2)]);product=a%matmul(b)
    out=reshape(product,[a%n_rows,size(b,2)])
  end subroutine
  subroutine dense_csr(a,b,out)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:)
    out=reshape(dense_csr_product(a,b),[size(a,1),b%n_cols])
  end subroutine
  subroutine csr_tensor(a,b,out)
    type(csr_matrix),intent(in)::a
    real(dp),intent(in)::b(:,:,:)
    real(dp),allocatable,intent(out)::out(:,:,:)
    real(dp),allocatable::product(:,:)
    integer::count
    call a%validate()
    call require(size(b,2)>0,'safe_sparse_dot sparse tensor zero contraction cannot be inferred')
    count=elements([a%n_rows,size(b,1),size(b,3)]);product=a%matmul(right_tensor(b))
    out=reshape(product,[a%n_rows,size(b,1),size(b,3)])
  end subroutine
  subroutine tensor_csr(a,b,out)
    real(dp),intent(in)::a(:,:,:)
    type(csr_matrix),intent(in)::b
    real(dp),allocatable,intent(out)::out(:,:,:)
    call require(size(a,3)>0,'safe_sparse_dot sparse tensor zero contraction cannot be inferred')
    out=reshape(dense_csr_product(left_tensor(a),b),[size(a,1),size(a,2),b%n_cols])
  end subroutine
end module
