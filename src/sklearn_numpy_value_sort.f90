! Scalar Fortran adaptation of Intel x86-simd-sort value quicksort, revision
! 9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d, used by NumPy 2.2.6 (BSD-3-Clause).
! Copyright (C) 2022 Intel Corporation; Copyright (C) 2021 Serge Sans Paille.
! Pair tables follow Bert Dobbelaere's networks as shipped by that revision.
! See LICENSES/x86-simd-sort-BSD and THIRD_PARTY_NOTICES.md.
module sklearn_numpy_value_sort
  use sklearn_common,only:dp
  use sklearn_numpy_ordering,only:numpy_stl_sort_values
  use,intrinsic::ieee_arithmetic
  implicit none
  private
  public::numpy_value_sort
  integer,parameter::net4(2,5)=reshape([ &
    0,2,1,3,0,1,2,3,1,2],[2,5])
  integer,parameter::net8(2,19)=reshape([ &
    0,2,1,3,4,6,5,7,0,4,1,5, &
    2,6,3,7,0,1,2,3,4,5,6,7, &
    2,4,3,5,1,4,3,6,1,2,3,4, &
    5,6],[2,19])
  integer,parameter::net16(2,60)=reshape([ &
    0,13,1,12,2,15,3,14,4,8,5,6, &
    7,11,9,10,0,5,1,7,2,9,3,4, &
    6,13,8,14,10,15,11,12,0,1,2,3, &
    4,5,6,8,7,9,10,11,12,13,14,15, &
    0,2,1,3,4,10,5,11,6,7,8,9, &
    12,14,13,15,1,2,3,12,4,6,5,7, &
    8,10,9,11,13,14,1,4,2,6,5,8, &
    7,10,9,13,11,14,2,4,3,6,9,12, &
    11,13,3,5,6,8,7,9,10,12,3,4, &
    5,6,7,8,9,10,11,12,6,7,8,9],[2,60])
  integer,parameter::net32(2,185)=reshape([ &
    0,1,2,3,4,5,6,7,8,9,10,11, &
    12,13,14,15,16,17,18,19,20,21,22,23, &
    24,25,26,27,28,29,30,31,0,2,1,3, &
    4,6,5,7,8,10,9,11,12,14,13,15, &
    16,18,17,19,20,22,21,23,24,26,25,27, &
    28,30,29,31,0,4,1,5,2,6,3,7, &
    8,12,9,13,10,14,11,15,16,20,17,21, &
    18,22,19,23,24,28,25,29,26,30,27,31, &
    0,8,1,9,2,10,3,11,4,12,5,13, &
    6,14,7,15,16,24,17,25,18,26,19,27, &
    20,28,21,29,22,30,23,31,0,16,1,8, &
    2,4,3,12,5,10,6,9,7,14,11,13, &
    15,31,17,24,18,20,19,28,21,26,22,25, &
    23,30,27,29,1,2,3,5,4,8,6,22, &
    7,11,9,25,10,12,13,14,17,18,19,21, &
    20,24,23,27,26,28,29,30,1,17,2,18, &
    3,19,4,20,5,10,7,23,8,24,11,27, &
    12,28,13,29,14,30,21,26,3,17,4,16, &
    5,21,6,18,7,9,8,20,10,26,11,23, &
    13,25,14,28,15,27,22,24,1,4,3,8, &
    5,16,7,17,9,21,10,22,11,19,12,20, &
    14,24,15,26,23,28,27,30,2,5,7,8, &
    9,18,11,17,12,16,13,22,14,20,15,19, &
    23,24,26,29,2,4,6,12,9,16,10,11, &
    13,17,14,18,15,22,19,25,20,21,27,29, &
    5,6,8,12,9,10,11,13,14,16,15,17, &
    18,20,19,23,21,22,25,26,3,5,6,7, &
    8,9,10,12,11,14,13,16,15,18,17,20, &
    19,21,22,23,24,25,26,28,3,4,5,6, &
    7,8,9,10,11,12,13,14,15,16,17,18, &
    19,20,21,22,23,24,25,26,27,28],[2,185])
contains
  elemental real(dp) function low(a,b)result(v)
    real(dp),intent(in)::a,b
    v=b;if(a<b)v=a
  end function
  elemental real(dp) function high(a,b)result(v)
    real(dp),intent(in)::a,b
    v=b;if(a>b)v=a
  end function
  subroutine coex(a,b)
    real(dp),intent(inout)::a(0:7),b(0:7)
    real(dp)::v(0:7)
    v=low(a,b);b=high(a,b);a=v
  end subroutine
  subroutine optimal(regs,n)
    real(dp),intent(inout)::regs(0:,0:)
    integer,intent(in)::n
    integer::i
    select case(n)
    case(1)
    case(2)
      call coex(regs(:,0),regs(:,1))
    case(4)
      do i=1,size(net4,2)
        call coex(regs(:,net4(1,i)),regs(:,net4(2,i)))
      end do
    case(8)
      do i=1,size(net8,2)
        call coex(regs(:,net8(1,i)),regs(:,net8(2,i)))
      end do
    case(16)
      do i=1,size(net16,2)
        call coex(regs(:,net16(1,i)),regs(:,net16(2,i)))
      end do
    case(32)
      do i=1,size(net32,2)
        call coex(regs(:,net32(1,i)),regs(:,net32(2,i)))
      end do
    end select
  end subroutine
  function swizzle(v,scale,reverse)result(other)
    real(dp),intent(in)::v(0:7)
    integer,intent(in)::scale
    logical,intent(in)::reverse
    real(dp)::other(0:7)
    integer::i,base,offset
    do i=0,7
      base=(i/scale)*scale;offset=mod(i,scale)
      if(reverse)then
        other(i)=v(base+scale-1-offset)
      else
        other(i)=v(base+mod(offset+scale/2,scale))
      end if
    end do
  end function
  recursive subroutine cross_merge(regs,n,scale)
    real(dp),intent(inout)::regs(0:,0:)
    integer,intent(in)::n,scale
    integer::i
    if(n<=1)return
    do i=n/2,n-1
      regs(:,i)=swizzle(regs(:,i),scale,.true.)
    end do
    do i=0,n/2-1
      call coex(regs(:,i),regs(:,n-1-i))
    end do
    call cross_merge(regs(:,:n/2-1),n/2,scale)
    call cross_merge(regs(:,n/2:n-1),n/2,scale)
  end subroutine
  subroutine sort_vectors(regs,n)
    real(dp),intent(inout)::regs(0:,0:)
    integer,intent(in)::n
    integer::scale,s,i,lane
    real(dp)::other(0:7)
    logical::first
    call optimal(regs,n)
    scale=2
    do while(scale<=8)
      call cross_merge(regs,n,scale)
      s=scale;first=.true.
      do while(s>=2)
        do i=0,n-1
          other=swizzle(regs(:,i),s,first)
          call coex(other,regs(:,i))
          do lane=0,7
            if(mod(lane,s)<s/2)regs(lane,i)=other(lane)
          end do
        end do
        s=s/2;first=.false.
      end do
      scale=scale*2
    end do
  end subroutine
  subroutine network_sort(x)
    real(dp),intent(inout)::x(:)
    real(dp)::regs(0:7,0:31)
    integer::n,nv,i
    n=size(x);nv=1
    do while(nv*8<n)
      nv=nv*2
    end do
    regs=ieee_value(0._dp,ieee_positive_inf)
    do i=0,n-1
      regs(mod(i,8),i/8)=x(i+1)
    end do
    call sort_vectors(regs,nv)
    do i=0,n-1
      x(i+1)=regs(mod(i,8),i/8)
    end do
  end subroutine
  subroutine pivot_smart(x,left,right,pivot,state)
    real(dp),intent(in)::x(0:)
    integer,intent(in)::left,right
    real(dp),intent(out)::pivot
    integer,intent(out)::state
    real(dp)::regs(0:7,0:3),samples(0:31),small,big,common,value1,value2
    integer::delta,i,j,found
    delta=(right-left-8)/4
    do i=0,3
      regs(:,i)=x(left+delta*i:left+delta*i+7)
    end do
    call sort_vectors(regs,4)
    do i=0,31
      samples(i)=regs(mod(i,8),i/8)
    end do
    small=samples(0);big=samples(31);pivot=samples(16);state=0
    if(small==big)then
      common=pivot;found=right+1
      do i=left,right
        if(x(i)/=common)then
          found=i;value1=x(i);exit
        end if
      end do
      if(found==right+1)then
        state=1;return
      end if
      do j=found,right
        if(x(j)/=common.and.x(j)/=value1)exit
      end do
      if(j==right+1)then
        pivot=max(value1,common);state=2;return
      end if
      value2=x(j);pivot=max(min(value1,value2),min(max(value1,value2),common))
    else if(pivot==small)then
      pivot=ieee_next_after(pivot,ieee_value(0._dp,ieee_positive_inf))
    end if
  end subroutine
  subroutine store8(x,lstore,rstore,v,pivot,small,big)
    real(dp),intent(inout)::x(0:)
    integer,intent(inout)::lstore,rstore
    real(dp),intent(in)::v(0:7),pivot
    real(dp),intent(inout)::small,big
    real(dp)::lower(8),upper(8)
    integer::i,nlow,nhigh
    nlow=0;nhigh=0
    do i=0,7
      if(v(i)<small)small=v(i)
      if(v(i)>big)big=v(i)
      if(v(i)>=pivot)then
        nhigh=nhigh+1;upper(nhigh)=v(i)
      else
        nlow=nlow+1;lower(nlow)=v(i)
      end if
    end do
    x(lstore:lstore+nlow-1)=lower(:nlow);x(rstore-nhigh:rstore-1)=upper(:nhigh)
    lstore=lstore+nlow;rstore=rstore-nhigh
  end subroutine
  integer function partition_values(x,first,last,pivot,small,big)result(pos)
    real(dp),intent(inout)::x(0:)
    integer,intent(in)::first,last
    real(dp),intent(in)::pivot
    real(dp),intent(out)::small,big
    real(dp)::bl(0:7,8),br(0:7,8),align(0:7,8),block(0:7,8),tmp
    integer::left,right,lstore,rstore,i,j,extra,unroll,width
    left=first;right=last;small=ieee_value(0._dp,ieee_positive_inf);big=-small
    do i=1,mod(right-left,8)
      if(x(left)<small)small=x(left)
      if(x(left)>big)big=x(left)
      if(x(left)>=pivot)then
        right=right-1;tmp=x(left);x(left)=x(right);x(right)=tmp
      else
        left=left+1
      end if
    end do
    unroll=8;if(right-left<192)unroll=1
    width=8*unroll;extra=mod((right-left)/8,unroll)
    lstore=left;rstore=right
    do j=1,extra
      align(:,j)=x(left+(j-1)*8:left+j*8-1)
    end do
    left=left+extra*8
    if(right-left==8)then
      block(:,1)=x(left:left+7)
      call store8(x,lstore,rstore,block(:,1),pivot,small,big);pos=lstore;return
    end if
    do j=1,unroll
      bl(:,j)=x(left+(j-1)*8:left+j*8-1)
      br(:,j)=x(right-width+(j-1)*8:right-width+j*8-1)
    end do
    left=left+width;right=right-width
    do while(right-left/=0)
      if(rstore-right<left-lstore)then
        right=right-width
        do j=1,unroll
          block(:,j)=x(right+(j-1)*8:right+j*8-1)
        end do
      else
        do j=1,unroll
          block(:,j)=x(left+(j-1)*8:left+j*8-1)
        end do
        left=left+width
      end if
      do j=1,unroll
        call store8(x,lstore,rstore,block(:,j),pivot,small,big)
      end do
    end do
    do j=1,unroll
      call store8(x,lstore,rstore,bl(:,j),pivot,small,big)
    end do
    do j=1,unroll
      call store8(x,lstore,rstore,br(:,j),pivot,small,big)
    end do
    do j=1,extra
      call store8(x,lstore,rstore,align(:,j),pivot,small,big)
    end do
    pos=lstore
  end function
  recursive subroutine quicksort(x,left,right,depth)
    real(dp),intent(inout)::x(0:)
    integer,intent(in)::left,right,depth
    real(dp)::pivot,small,big
    integer::state,pos
    if(right<=left)return
    if(depth<=0)then
      call numpy_stl_sort_values(x(left:right));return
    end if
    if(right-left+1<=256)then
      call network_sort(x(left:right));return
    end if
    call pivot_smart(x,left,right,pivot,state)
    if(state==1)return
    pos=partition_values(x,left,right+1,pivot,small,big)
    if(state==2)return
    if(pivot/=small)call quicksort(x,left,pos-1,depth-1)
    if(pivot/=big)call quicksort(x,pos,right,depth-1)
  end subroutine
  subroutine numpy_value_sort(x)
    real(dp),intent(inout)::x(:)
    integer::i,nans,n,depth
    n=size(x);if(n<=1)return
    nans=0
    do i=1,n
      if(ieee_is_nan(x(i)))then
        nans=nans+1;x(i)=ieee_value(0._dp,ieee_positive_inf)
      end if
    end do
    depth=2*(bit_size(n)-leadz(n)-1)
    call quicksort(x,0,n-1,depth)
    if(nans>0)x(n-nans+1:)=ieee_value(0._dp,ieee_quiet_nan)
  end subroutine
end module
