! OpenBLAS 0.3.29 SkylakeX NT product ordering for sklearn RidgeGCV.
! Original MIT layout integration; translated reduction rules retain BSD
! notices in LICENSES/OpenBLAS-covariance-BSD and OpenBLAS-level3-BSD.
module sklearn_ridge_covariance_product
  use sklearn_common,only:dp,require
  use sklearn_blas_reduction,only:ddot_lanes
  use,intrinsic::ieee_arithmetic,only:ieee_fma
  implicit none
  private
  public::ridge_covariance_product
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
  function ridge_covariance_product(q,weights)result(a)
    real(dp),contiguous,intent(in)::q(:,:)
    real(dp),intent(in)::weights(:)
    real(dp),allocatable::a(:,:),weighted(:,:)
    real(dp)::lane(4),part
    integer::d,r,i,j,k,first,count,whole,kk,l,lanes,start,height,mr,nc,column_start,column_count
    logical::small
    d=size(q,1);r=size(q,2)
    call require(size(weights)==r,'Ridge covariance factor weight length mismatch')
    allocate(a(d,d));a=0
    if(d==0.or.r==0)return
    weighted=q*spread(weights,1,d)
    if(d==1)then
      a(1,1)=ddot_lanes(weighted(1,:),q(1,:));return
    end if
    small=real(d,dp)*real(d,dp)*real(r,dp)<=1.e6_dp
    do i=1,d
      do j=1,d
        ! Row-major (Q*w) @ Q.T becomes a column-major NT product with
        ! swapped logical output indices. Keep every entry's own reduction.
        if(small)then
          part=0
          do k=1,r;part=ieee_fma(q(j,k),weighted(i,k),part);end do
          a(i,j)=part
        else
          start=0;height=row_block(d)
          do while(j-1>=start+height)
            start=start+height;height=row_block(d-start)
          end do
          mr=tile_width(height,j-1-start,[16,8,4,2,1])
          column_start=((i-1)/8640)*8640;column_count=min(8640,d-column_start)
          nc=tile_width(column_count,i-1-column_start,[12,10,8,6,4,2,1])
          lanes=1
          ! The DYNAMIC_ARCH level-3 driver packs the first row panel in
          ! 3*UNROLL_N (=6) column updates. Later row panels consume the full
          ! packed column panel, enabling the twelve-column kernel.
          if(start>0.and.nc==12)then
            if(mr<=2)lanes=4
            if(mr==4)lanes=2
          end if
          first=0
          do while(first<r)
            count=r-first
            if(count>=768)then
              count=384
            else if(count>384)then
              count=((count/2+15)/16)*16
            end if
            lane=0;whole=count-mod(count,lanes)
            do kk=0,whole-1
              k=first+kk+1;l=mod(kk,lanes)+1
              lane(l)=ieee_fma(q(j,k),weighted(i,k),lane(l))
            end do
            part=lane(1)
            if(lanes==2)part=lane(1)+lane(2)
            if(lanes==4)part=(lane(1)+lane(2))+(lane(3)+lane(4))
            do kk=whole,count-1
              k=first+kk+1;part=ieee_fma(q(j,k),weighted(i,k),part)
            end do
            a(i,j)=a(i,j)+part;first=first+count
          end do
        end if
      end do
    end do
  end function
end module
