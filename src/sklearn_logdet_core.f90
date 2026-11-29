! Internal LU core: OpenBLAS 0.3.29 getf2_k.c, getrf_single.c, iamax_sse2.S.
! Copyright 2009, 2010 The University of Texas at Austin; BSD-2-Clause.
! Retained full terms: LICENSES/OpenBLAS-level3-BSD.
! Portable dot/GEMV, owned storage and IEEE adapters are MIT contributions.
module sklearn_logdet_core
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_value,ieee_negative_inf,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  ! Internal implementation/evidence entry; not exported by sklearn facade.
  public::factor_logdet
contains
  elemental real(dp) function sse_max(a,b)result(value)
    real(dp),intent(in)::a,b
    value=b
    if(.not.(ieee_is_nan(a).or.ieee_is_nan(b)))then
      if(a>b)value=a
    end if
  end function
  logical function unordered_equal(a,b)result(yes)
    real(dp),intent(in)::a,b
    yes=ieee_is_nan(a).or.ieee_is_nan(b)
    if(.not.yes)yes=a==b
  end function
  integer function nan_pivot(values,offset_odd)result(pivot)
    real(dp),intent(in)::values(:)
    logical,intent(in)::offset_odd
    real(dp)::lanes(2,4),maximum
    integer::n,left,pos,lane,block,i,first
    logical::aligned,found
    ! Portable emulation of the Source IDAMAX SSE2 max/find passes. Scalar
    ! COMISD/JE treats unordered as equal; vector CMPEQPD does not.
    n=size(values);lanes=abs(values(1));left=n-1;pos=2;aligned=left>7
    if(aligned.and..not.offset_odd)then
      lanes(:,4)=sse_max(lanes(:,4),abs(values(pos)));pos=pos+1;left=left-1
    end if
    do while(left>=16)
      do block=1,2
        do lane=1,4
          lanes(:,lane)=sse_max(lanes(:,lane),abs(values(pos:pos+1)));pos=pos+2
        end do
      end do
      left=left-16
    end do
    if(btest(left,3))then
      do lane=1,4
        lanes(:,lane)=sse_max(lanes(:,lane),abs(values(pos:pos+1)));pos=pos+2
      end do
    end if
    if(btest(left,2))then
      do lane=1,2
        lanes(:,lane)=sse_max(lanes(:,lane),abs(values(pos:pos+1)));pos=pos+2
      end do
    end if
    if(btest(left,1))then
      lanes(:,3)=sse_max(lanes(:,3),abs(values(pos:pos+1)));pos=pos+2
    end if
    if(btest(left,0))lanes(:,4)=sse_max(lanes(:,4),abs(values(pos)))
    lanes(:,1)=sse_max(lanes(:,1),lanes(:,2));lanes(:,3)=sse_max(lanes(:,3),lanes(:,4))
    lanes(:,1)=sse_max(lanes(:,1),lanes(:,3));maximum=sse_max(lanes(2,1),lanes(1,1))
    first=1
    if(aligned.and.offset_odd)then
      if(unordered_equal(abs(values(1)),maximum))then
        pivot=1;return
      end if
      first=2
    end if
    do while(n-first+1>=8)
      found=.false.
      if(.not.ieee_is_nan(maximum))then
        do i=first,first+7
          if(.not.ieee_is_nan(values(i)))found=found.or.abs(values(i))==maximum
        end do
      end if
      if(found)then
        do i=first,first+7
          if(unordered_equal(abs(values(i)),maximum))then
            pivot=i;return
          end if
        end do
      end if
      first=first+8
    end do
    do i=first,n
      if(unordered_equal(abs(values(i)),maximum))then
        pivot=i;return
      end if
    end do
    pivot=n
  end function
  real(dp) function product(a,b)result(value)
    real(dp),intent(in)::a,b
    ! Round the product independently of its following accumulation.
    value=ieee_fma(a,b,0._dp)
  end function
  real(dp) function dot(a,b)result(value)
    real(dp),intent(in)::a(:),b(:)
    integer::k
    value=0
    do k=1,size(a);value=value+product(a(k),b(k));end do
  end function
  subroutine factor_logdet(a,lu,pivots,info,sign_det,logabsdet)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::lu(:,:)
    integer,allocatable,intent(out)::pivots(:)
    integer,intent(out)::info,sign_det
    real(dp),intent(out)::logabsdet
    type(ieee_status_type)::status
    integer::n,j
    call require(size(a,1)==size(a,2),'fast_logdet requires a square matrix')
    n=size(a,1);lu=a;allocate(pivots(n));info=0;sign_det=1
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(n>0)call panel(1,n)
    logabsdet=ieee_value(0._dp,ieee_negative_inf)
    if(info/=0)then
      sign_det=0
    else
      logabsdet=0
      do j=1,n
        if(lu(j,j)<0)sign_det=-sign_det
        logabsdet=logabsdet+log(abs(lu(j,j)))
      end do
    end if
    call ieee_set_status(status)
  contains
    recursive subroutine panel(first,width)
      integer,intent(in)::first,width
      integer::blocking,s,last,jb,i,j,k,p
      real(dp)::temp
      ! Source GETRF single-thread recursive panels, four-column rounding.
      blocking=min(256,((width/2+3)/4)*4);last=first+width-1
      if(blocking<=8)then
        call getf2(first,width);return
      end if
      do s=first,last,blocking
        jb=min(blocking,last-s+1);call panel(s,jb)
        if(s+jb<=last)then
          do j=s+jb,last
            do k=s,s+jb-1
              p=pivots(k)
              if(p/=k)then
                temp=lu(k,j);lu(k,j)=lu(p,j);lu(p,j)=temp
              end if
            end do
            do i=s+1,s+jb-1
              lu(i,j)=lu(i,j)-dot(lu(i,s:i-1),lu(s:i-1,j))
            end do
            do i=s+jb,n
              lu(i,j)=lu(i,j)-dot(lu(i,s:s+jb-1),lu(s:s+jb-1,j))
            end do
          end do
        end if
      end do
      ! Deferred pivots on the previously factored columns.
      do s=first,last,blocking
        jb=min(blocking,last-s+1)
        do k=s+jb,last
          p=pivots(k)
          if(p/=k)then
            do j=s,s+jb-1
              temp=lu(k,j);lu(k,j)=lu(p,j);lu(p,j)=temp
            end do
          end if
        end do
      end do
    end subroutine
    subroutine getf2(first,width)
      integer,intent(in)::first,width
      integer::i,j,k,p
      real(dp)::temp,pivot,largest,inverse
      do j=first,first+width-1
      ! Apply old pivots to the new column, then solve the upper entries.
      do i=first,j-1
        p=pivots(i)
        if(p/=i)then
          temp=lu(i,j);lu(i,j)=lu(p,j);lu(p,j)=temp
        end if
      end do
      do i=first+1,j-1;lu(i,j)=lu(i,j)-dot(lu(i,first:i-1),lu(first:i-1,j));end do
      do i=j,n
        if(j>first)lu(i,j)=lu(i,j)-dot(lu(i,first:j-1),lu(first:j-1,j))
      end do
      p=j;largest=abs(lu(j,j))
      do i=j+1,n
        if(abs(lu(i,j))>largest)then
          p=i;largest=abs(lu(i,j))
        end if
      end do
      if(any(ieee_is_nan(lu(j:,j))))p=j-1+nan_pivot(lu(j:,j),mod(j-1,2)==1.and.mod(n+1,2)==1)
      pivots(j)=p;if(p/=j)sign_det=-sign_det
      pivot=lu(p,j)
      if(pivot/=0)then
        ! Preserve the configured Source GETF2 guard: subnormal/NaN pivots
        ! record a pivot but do not swap or scale. No substitute tiny divide.
        if(abs(pivot)>=tiny(1._dp))then
          inverse=1/pivot
          if(p/=j)then
            do k=first,j
              temp=lu(j,k);lu(j,k)=lu(p,k);lu(p,k)=temp
            end do
          end if
          if(inverse==0)then
            ! Source optimized SCAL overwrites with zero, even for Inf/NaN.
            lu(j+1:,j)=0
          else
            do i=j+1,n;lu(i,j)=product(inverse,lu(i,j));end do
          end if
        end if
      else
        if(info==0)info=j
      end if
      end do
    end subroutine
  end subroutine
end module
