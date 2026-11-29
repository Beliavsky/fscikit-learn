! sklearn 1.6.1 utils/extmath.py safe_sparse_dot (BSD-3-Clause).
! CSR multiplication adapts SciPy 1.15.3 sparse/sparsetools/csr.h (BSD-3-Clause),
! which credits Bank and Douglas's Sparse Matrix Multiplication Package (SMMP).
! Notices: LICENSES/scikit-learn-COPYING, LICENSES/scipy-sparsetools-BSD.
! Native rank/output adapters and quiet IEEE handling are MIT contributions.
module sklearn_sparse_dot
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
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
  end interface
contains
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
