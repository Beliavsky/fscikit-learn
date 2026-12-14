! RidgeGCV sparse multidot diagonal: sklearn 1.6.1 (BSD-3-Clause).
! Original MIT batching/layout integration; OpenBLAS reduction rules retain
! notices in LICENSES/OpenBLAS-covariance-BSD and OpenBLAS-level3-BSD.
module sklearn_ridge_leverage
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_ridge_sparse_moments,only:ridge_numpy_sum
  use sklearn_numpy_matvec,only:numpy_matvec
  use,intrinsic::ieee_arithmetic,only:ieee_fma
  implicit none
  private
  public::ridge_batch_product,ridge_batch_diagonal,ridge_sparse_leverage
contains
  integer function tile_width(length,index,choices)result(width)
    integer,intent(in)::length,index,choices(:)
    integer::remaining,local,whole,k
    remaining=length;local=index;width=1
    do k=1,size(choices)
      width=choices(k);whole=(remaining/width)*width
      if(local<whole)return
      local=local-whole;remaining=remaining-whole
    end do
  end function
  integer function row_block(remaining)result(width)
    integer,intent(in)::remaining
    width=remaining
    if(remaining>=384)then
      width=192
    else if(remaining>192)then
      width=((remaining/2+15)/16)*16
    end if
  end function
  function ridge_batch_product(x,a)result(y)
    real(dp),contiguous,intent(in)::x(:,:),a(:,:)
    real(dp),allocatable::y(:,:)
    real(dp)::lane(8),part
    integer::n,d,i,j,k,l,first,count,whole,kk,lanes,start,height,mr,nc,column_start,column_count,tail
    logical::small,special
    n=size(x,1);d=size(x,2)
    call require(all(shape(a)==[d,d]),'Ridge leverage inverse dimensions mismatch')
    allocate(y(n,d));y=0
    if(n==0.or.d==0)return
    if(d==1)then
      if(n==1)then
        y(1,1)=x(1,1)*a(1,1)
      else if(a(1,1)/=0)then
        do i=1,n;y(i,1)=ieee_fma(a(1,1),x(i,1),0._dp);end do
      end if
      return
    else if(n==1)then
      y(1,:)=numpy_matvec(a,x(1,:),transposed=.true.,c_order=.true.);return
    end if
    ! Two C-order operands map to the reversed column-major NN product.
    small=real(n,dp)*real(d,dp)*real(d,dp)<=1.e6_dp;tail=mod(d,8)
    do i=1,n
      do j=1,d
        if(small)then
          if(d>=16.and.tail>0.and.tail<=4.and.j>d-tail)then
            lane=0
            do k=1,d
              l=mod(k-1,8)+1;lane(l)=ieee_fma(a(k,j),x(i,k),lane(l))
            end do
            special=tail==4.or.i<=(n/4)*4
            if(special)then
              part=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
            else
              part=((lane(7)+lane(3))+(lane(5)+lane(1)))+((lane(8)+lane(4))+(lane(6)+lane(2)))
            end if
          else
            part=0
            do k=1,d;part=ieee_fma(a(k,j),x(i,k),part);end do
          end if
          y(i,j)=part
        else
          start=0;height=row_block(d)
          do while(j-1>=start+height)
            start=start+height;height=row_block(d-start)
          end do
          mr=tile_width(height,j-1-start,[16,8,4,2,1])
          column_start=((i-1)/8640)*8640;column_count=min(8640,n-column_start)
          nc=tile_width(column_count,i-1-column_start,[12,10,8,6,4,2,1]);lanes=1
          if(start>0.and.nc==12)then
            if(mr<=2)lanes=4
            if(mr==4)lanes=2
          end if
          first=0
          do while(first<d)
            count=d-first
            if(count>=768)then
              count=384
            else if(count>384)then
              count=((count/2+15)/16)*16
            end if
            lane=0;whole=count-mod(count,lanes)
            do kk=0,whole-1
              k=first+kk+1;l=mod(kk,lanes)+1;lane(l)=ieee_fma(a(k,j),x(i,k),lane(l))
            end do
            part=lane(1)
            if(lanes==2)part=lane(1)+lane(2)
            if(lanes==4)part=(lane(1)+lane(2))+(lane(3)+lane(4))
            do kk=whole,count-1
              k=first+kk+1;part=ieee_fma(a(k,j),x(i,k),part)
            end do
            y(i,j)=y(i,j)+part;first=first+count
          end do
        end if
      end do
    end do
  end function
  function ridge_batch_diagonal(x,a)result(diagonal)
    real(dp),contiguous,intent(in)::x(:,:),a(:,:)
    real(dp),allocatable::diagonal(:),product(:,:)
    real(dp),allocatable,volatile::terms(:)
    integer::i
    product=ridge_batch_product(x,a);allocate(diagonal(size(x,1)),terms(size(x,2)))
    do i=1,size(x,1)
      terms=product(i,:)*x(i,:)
      ! NumPy's sum reduction adds the positive-zero identity to its pairwise
      ! subtotal, including a singleton negative zero and empty contraction.
      diagonal(i)=0._dp+ridge_numpy_sum(terms)
    end do
  end function
  function ridge_sparse_leverage(x,a,means,scale,intercept)result(diagonal)
    type(csr_matrix),intent(in)::x
    real(dp),contiguous,intent(in)::a(:,:)
    real(dp),intent(in)::means(:),scale(:)
    logical,intent(in)::intercept
    real(dp),allocatable::diagonal(:),batch(:,:)
    real(dp),volatile::shift
    integer::first,last,rows,d,i,j,k
    call x%validate();d=x%n_cols+merge(1,0,intercept)
    call require(x%n_cols>0.and.size(means)==x%n_cols.and.size(scale)==x%n_rows, &
      'Ridge sparse leverage dimensions mismatch')
    call require(all(shape(a)==[d,d]),'Ridge sparse leverage inverse dimensions mismatch')
    allocate(diagonal(x%n_rows))
    do first=1,x%n_rows,x%n_cols
      last=min(x%n_rows,first+x%n_cols-1);rows=last-first+1
      allocate(batch(rows,d));batch=0
      do i=first,last
        do k=x%indptr(i),x%indptr(i+1)-1
          j=x%indices(k);batch(i-first+1,j)=batch(i-first+1,j)+x%data(k)
        end do
        if(intercept)then
          do j=1,x%n_cols
            shift=means(j)*scale(i);batch(i-first+1,j)=batch(i-first+1,j)-shift
          end do
          batch(i-first+1,d)=scale(i)
        end if
      end do
      diagonal(first:last)=ridge_batch_diagonal(batch,a);deallocate(batch)
    end do
  end function
end module
