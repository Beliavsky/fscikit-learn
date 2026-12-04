! Standard real symmetric LOBPCG path used by sklearn spectral embedding.
! Adapted from SciPy 1.15.3 _eigen/lobpcg/lobpcg.py (BSD-3-Clause).
! See LICENSES/scipy-COPYING and THIRD_PARTY_NOTICES.md.
module sklearn_lobpcg
  use sklearn_common,only:dp,require,check_x,symmetric_eigen,solve_upper
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_fma
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::lobpcg_standard
contains
  subroutine upper_factor(a,r,info)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::r(:,:)
    integer,intent(out)::info
    real(dp)::value
    integer::i,j,l,n
    n=size(a,1);allocate(r(n,n));r=0;info=0
    do j=1,n
      do i=1,j
        if(i==j)then
          value=a(i,j)-dot_product(r(:i-1,i),r(:i-1,j))
          if(.not.ieee_is_finite(value).or.value<=0)then
            info=i;return
          end if
          r(i,j)=sqrt(value)
        else
          value=a(i,j)
          do l=1,i-1
            value=ieee_fma(-r(l,i),r(l,j),value)
          end do
          r(i,j)=value*(1._dp/r(i,i))
        end if
      end do
    end do
  end subroutine
  subroutine orthonormalize(x,inverse,info)
    real(dp),intent(inout)::x(:,:)
    real(dp),allocatable,intent(out)::inverse(:,:)
    integer,intent(out)::info
    real(dp),allocatable::r(:,:),unit(:),gram(:,:)
    integer::j,k
    k=size(x,2);gram=matmul(transpose(x),x)
    call upper_factor(gram,r,info);if(info/=0)return
    allocate(inverse(k,k),unit(k))
    do j=1,k
      unit=0;unit(j)=1;inverse(:,j)=solve_upper(r,unit)
    end do
    x=matmul(x,inverse)
  end subroutine
  subroutine small_eigen(a,values,vectors,b,info)
    real(dp),intent(in)::a(:,:)
    real(dp),optional,intent(in)::b(:,:)
    real(dp),allocatable,intent(out)::values(:),vectors(:,:)
    integer,intent(out)::info
    real(dp),allocatable::r(:,:),inverse(:,:),unit(:),c(:,:)
    integer::i,j,n
    n=size(a,1);info=0;allocate(values(n),vectors(n,n));c=a
    if(present(b))then
      call upper_factor(b,r,info);if(info/=0)return
      allocate(inverse(n,n),unit(n))
      do j=1,n
        unit=0;unit(j)=1;inverse(:,j)=solve_upper(r,unit)
      end do
      c=matmul(transpose(inverse),matmul(a,inverse))
    end if
    ! SciPy eigh reads the lower triangle by default.
    do j=1,n
      do i=1,j-1
        c(i,j)=c(j,i)
      end do
    end do
    if(.not.all(ieee_is_finite(c)))then
      info=-1;return
    end if
    call symmetric_eigen(c,values,vectors)
    values=values(n:1:-1);vectors=vectors(:,n:1:-1)
    if(present(b))vectors=matmul(inverse,vectors)
  end subroutine
  subroutine lobpcg_standard(a,initial,values,vectors,tol,max_iter,info,residual_norms,iterations)
    real(dp),intent(in)::a(:,:),initial(:,:),tol
    integer,intent(in)::max_iter
    real(dp),allocatable,intent(out)::values(:),vectors(:,:),residual_norms(:)
    integer,intent(out)::info,iterations
    real(dp),allocatable::x(:,:),ax(:,:),p(:,:),ap(:,:),r(:,:),ar(:,:),pr(:,:),apr(:,:), &
      residual(:,:),norms(:),best(:,:),lambda(:),q(:,:),inv(:,:),ga(:,:),gb(:,:), &
      xax(:,:),xar(:,:),rar(:,:),xbx(:,:),rbr(:,:),xbr(:,:),pap(:,:),pbp(:,:), &
      xap(:,:),rap(:,:),xbp(:,:),rbp(:,:),pp(:,:),app(:,:)
    real(dp)::threshold,error,best_error
    integer,allocatable::active(:)
    logical,allocatable::mask(:)
    logical::restart,forced_restart,explicit_gram
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    integer::n,k,i,j,m,step,status,dimension
    call check_x(a);call check_x(initial);n=size(a,1);k=size(initial,2)
    call require(size(a,2)==n.and.size(initial,1)==n.and.k<=n,'LOBPCG dimensions mismatch')
    call require(ieee_is_finite(tol).and.max_iter>=0,'invalid LOBPCG controls')
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    iterations=0;info=0
    if(n<5*k)then
      call small_eigen(a,lambda,q,info=status)
      values=lambda(:k);vectors=q(:,:k)
    else
      threshold=tol;if(threshold<=0)threshold=n*sqrt(epsilon(1._dp))
      x=initial;call orthonormalize(x,inv,status)
      if(status/=0)then
        info=-1;goto 900
      end if
      ax=matmul(a,x);call small_eigen(matmul(transpose(x),ax),lambda,q,info=status)
      if(status/=0)then
        info=-2;goto 900
      end if
      x=matmul(x,q);ax=matmul(ax,q)
      allocate(mask(k));mask=.true.;best_error=huge(1._dp);restart=.true.;forced_restart=.false.;explicit_gram=.false.
      step=-1
      do while(step<max_iter)
        step=step+1;residual=ax-x*spread(lambda,1,n)
        norms=sqrt(abs(sum(residual*residual,dim=1)))
        if(.not.all(ieee_is_finite(norms)))then
          info=-4;goto 900
        end if
        error=sum(abs(norms))/k
        if(error<best_error)then
          best_error=error;best=x
        else if(error>2._dp**20*best_error)then
          forced_restart=.true.;ax=matmul(a,x)
        end if
        mask=mask.and.norms>threshold;m=count(mask)
        if(m==0)exit
        active=pack([(i,i=1,k)],mask);r=residual(:,active)
        if(step>0)then
          pr=p(:,active);apr=ap(:,active)
        end if
        r=r-matmul(x,matmul(transpose(x),r))
        call orthonormalize(r,inv,status);if(status/=0)exit
        ar=matmul(a,r)
        if(step>0)then
          call orthonormalize(pr,inv,status)
          if(status==0)then
            apr=matmul(apr,inv);restart=forced_restart
          else
            restart=.true.
          end if
        end if
        if(maxval(norms)<=sqrt(epsilon(1._dp)).or.explicit_gram)explicit_gram=.true.
        xar=matmul(transpose(x),ar);rar=matmul(transpose(r),ar)
        if(explicit_gram)then
          rar=.5_dp*(rar+transpose(rar));xax=matmul(transpose(x),ax);xax=.5_dp*(xax+transpose(xax))
          xbx=matmul(transpose(x),x);rbr=matmul(transpose(r),r);xbr=matmul(transpose(x),r)
        else
          xax=identity(k)*spread(lambda,1,k);xbx=identity(k);rbr=identity(m)
          if(allocated(xbr))deallocate(xbr)
          allocate(xbr(k,m));xbr=0
        end if
        if(.not.restart)then
          xap=matmul(transpose(x),apr);rap=matmul(transpose(r),apr);pap=matmul(transpose(pr),apr)
          xbp=matmul(transpose(x),pr);rbp=matmul(transpose(r),pr)
          if(explicit_gram)then
            pap=.5_dp*(pap+transpose(pap));pbp=matmul(transpose(pr),pr)
          else
            pbp=identity(m)
          end if
          dimension=k+2*m;call gram_blocks(dimension)
          ga(:k,k+m+1:)=xap;ga(k+1:k+m,k+m+1:)=rap;ga(k+m+1:,k+m+1:)=pap
          ga(k+m+1:,:k)=transpose(xap);ga(k+m+1:,k+1:k+m)=transpose(rap)
          gb(:k,k+m+1:)=xbp;gb(k+1:k+m,k+m+1:)=rbp;gb(k+m+1:,k+m+1:)=pbp
          gb(k+m+1:,:k)=transpose(xbp);gb(k+m+1:,k+1:k+m)=transpose(rbp)
          call small_eigen(ga,values,q,gb,status)
          if(status/=0)restart=.true.
        end if
        if(restart)then
          dimension=k+m;call gram_blocks(dimension)
          call small_eigen(ga,values,q,gb,status);if(status/=0)exit
        end if
        lambda=values(:k);q=q(:,:k)
        pp=matmul(r,q(k+1:k+m,:));app=matmul(ar,q(k+1:k+m,:))
        if(.not.restart)then
          pp=pp+matmul(pr,q(k+m+1:,:));app=app+matmul(apr,q(k+m+1:,:))
        end if
        x=matmul(x,q(:k,:))+pp;ax=matmul(ax,q(:k,:))+app
        p=pp;ap=app
      end do
      residual=ax-x*spread(lambda,1,n);norms=sqrt(abs(sum(residual*residual,dim=1)))
      if(sum(abs(norms))/k<best_error)best=x
      x=best;ax=matmul(a,x);xax=matmul(transpose(x),ax);xbx=matmul(transpose(x),x)
      xax=.5_dp*(xax+transpose(xax));xbx=.5_dp*(xbx+transpose(xbx))
      call small_eigen(xax,lambda,q,xbx,status)
      if(status/=0)then
        info=-3;goto 900
      end if
      values=lambda;vectors=matmul(x,q);iterations=step
    end if
    residual=matmul(a,vectors)-vectors*spread(values,1,n)
    residual_norms=sqrt(abs(sum(residual*residual,dim=1)))
    threshold=tol;if(threshold<=0)threshold=n*sqrt(epsilon(1._dp))
    if(.not.all(ieee_is_finite(residual_norms)))then
      info=-4
    else if(maxval(residual_norms)>threshold)then
      info=1
    end if
900 continue
    if(info<0)then
      if(allocated(values))deallocate(values)
      if(allocated(vectors))deallocate(vectors)
      if(allocated(residual_norms))deallocate(residual_norms)
      allocate(values(0),vectors(n,0),residual_norms(0))
    end if
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  contains
    subroutine gram_blocks(d)
      integer,intent(in)::d
      if(allocated(ga))deallocate(ga,gb)
      allocate(ga(d,d),gb(d,d));ga=0;gb=0
      ga(:k,:k)=xax;ga(:k,k+1:k+m)=xar;ga(k+1:k+m,:k)=transpose(xar);ga(k+1:k+m,k+1:k+m)=rar
      gb(:k,:k)=xbx;gb(:k,k+1:k+m)=xbr;gb(k+1:k+m,:k)=transpose(xbr);gb(k+1:k+m,k+1:k+m)=rbr
    end subroutine
  end subroutine
  function identity(n)result(a)
    integer,intent(in)::n
    real(dp)::a(n,n)
    integer::i
    a=0
    do i=1,n
      a(i,i)=1
    end do
  end function
end module
