! RidgeGCV sparse moment order: sklearn 1.6.1 and SciPy 1.15.3 sparsetools.
! Original MIT traversal adapters; see retained sklearn/SciPy BSD notices.
module sklearn_ridge_sparse_moments
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  private
  public::ridge_row_scale,ridge_sparse_product,ridge_sparse_mean,ridge_numpy_sum
contains
  function ridge_row_scale(x,scale)result(y)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::scale(:)
    type(csr_matrix)::y
    integer,allocatable::seen(:),columns(:),indices(:)
    real(dp),allocatable::sums(:),data(:)
    integer::i,k,j,count,offset,entry
    call x%validate();call require(size(scale)==x%n_rows,'RidgeCV sparse row scale length mismatch')
    y%n_rows=x%n_rows;y%n_cols=x%n_cols
    allocate(y%indptr(x%n_rows+1),indices(x%nnz()),data(x%nnz()))
    allocate(seen(x%n_cols),columns(x%n_cols),sums(x%n_cols));seen=0;offset=1;y%indptr(1)=1
    do i=1,x%n_rows
      count=0
      ! A zero DIA diagonal has no stored entries in the sparse product.
      if(scale(i)/=0)then
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k)
          if(seen(j)/=i)then
            count=count+1;columns(count)=j;seen(j)=i;sums(j)=0
          end if
          sums(j)=sums(j)+scale(i)*x%data(k)
        end do
      end if
      ! CSR matmat's linked-list accumulator emits reverse encounter order.
      do entry=count,1,-1
        j=columns(entry)
        if(sums(j)==0)cycle
        indices(offset)=j;data(offset)=sums(j);offset=offset+1
      end do
      y%indptr(i+1)=offset
    end do
    y%indices=indices(:offset-1);y%data=data(:offset-1)
  end function
  function ridge_sparse_product(x,gram)result(g)
    type(csr_matrix),intent(in)::x
    logical,intent(in)::gram
    real(dp),allocatable::g(:,:)
    type(csc_matrix)::columns
    integer::i,j,k,h,row,col
    call x%validate();columns=csc_from_csr(x)
    if(gram)then
      allocate(g(x%n_rows,x%n_rows));g=0
      do i=1,x%n_rows
        do k=x%indptr(i),x%indptr(i+1)-1
          col=x%indices(k)
          do h=columns%indptr(col),columns%indptr(col+1)-1
            row=columns%indices(h)
            g(i,row)=g(i,row)+x%data(k)*columns%data(h)
          end do
        end do
      end do
    else
      allocate(g(x%n_cols,x%n_cols));g=0
      ! X.T is CSC. Its matmat traversal is the transposed CSR product.
      do j=1,x%n_cols
        do k=columns%indptr(j),columns%indptr(j+1)-1
          row=columns%indices(k)
          do h=x%indptr(row),x%indptr(row+1)-1
            col=x%indices(h)
            g(col,j)=g(col,j)+columns%data(k)*x%data(h)
          end do
        end do
      end do
    end if
  end function
  function ridge_sparse_mean(x,scale,mass,gram)result(mean)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::scale(:),mass
    logical,intent(in)::gram
    real(dp),allocatable::mean(:)
    type(csr_matrix)::weighted
    integer::i,k
    weighted=ridge_row_scale(x,scale)
    allocate(mean(x%n_cols));mean=0
    do i=1,x%n_rows
      do k=weighted%indptr(i),weighted%indptr(i+1)-1
        mean(weighted%indices(k))=mean(weighted%indices(k))+weighted%data(k)
      end do
    end do
    mean=mean/real(x%n_rows,dp)
    if(gram)then
      mean=mean*(real(x%n_rows,dp)/mass)
    else
      mean=(mean*real(x%n_rows,dp))/mass
    end if
  end function
  recursive real(dp) function ridge_numpy_sum(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::partial(8),left,right
    integer::n,i,j,whole,split
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n;value=value+a(i);end do
    else if(n<=128)then
      partial=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8;partial(j)=partial(j)+a(i+j-1);end do
      end do
      left=(partial(1)+partial(2))+(partial(3)+partial(4))
      right=(partial(5)+partial(6))+(partial(7)+partial(8));value=left+right
      do i=whole+1,n;value=value+a(i);end do
    else
      split=n/2;split=split-mod(split,8);value=ridge_numpy_sum(a(:split))+ridge_numpy_sum(a(split+1:))
    end if
  end function
end module
