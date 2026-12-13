! Internal reverse-communication adapter for the attributed ARPACK-NG subset.
! Original typed adapter: MIT. Vendored numerical routines retain BSD notices.
module sklearn_arpack
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::symmetric_arpack
  integer::debug_controls(24)
  common /fsk_arpack_debug/ debug_controls
  abstract interface
    subroutine arpack_operator(x,y)
      import dp
      real(dp),intent(in)::x(:)
      real(dp),intent(out)::y(:)
    end subroutine
  end interface
  interface
    subroutine fsk_arpack_dsaupd(ido,bmat,n,which,nev,tol,resid,ncv,v,ldv,iparam,ipntr,workd,workl,lworkl,info)
      import dp
      integer::ido,n,nev,ncv,ldv,lworkl,info,iparam(11),ipntr(11)
      character::bmat
      character(2)::which
      real(dp)::tol,resid(n),v(ldv,ncv),workd(3*n),workl(lworkl)
    end subroutine
    subroutine fsk_arpack_dseupd(rvec,howmny,selected,d,z,ldz,sigma,bmat,n,which,nev,tol, &
        resid,ncv,v,ldv,iparam,ipntr,workd,workl,lworkl,info)
      import dp
      integer::ldz,n,nev,ncv,ldv,lworkl,info,iparam(11),ipntr(11)
      logical::rvec,selected(ncv)
      character::howmny,bmat
      character(2)::which
      real(dp)::d(nev),z(ldz,nev),sigma,tol,resid(n),v(ldv,ncv),workd(3*n),workl(lworkl)
    end subroutine
  end interface
contains
  subroutine symmetric_arpack(n,k,operator,initial,values,vectors,tol,info,iterations,applications,selection,max_iter,sigma,ncv)
    integer,intent(in)::n,k
    procedure(arpack_operator)::operator
    real(dp),intent(in)::initial(:),tol
    real(dp),allocatable,intent(out)::values(:),vectors(:,:)
    integer,intent(out)::info
    integer,optional,intent(out)::iterations,applications
    character(*),optional,intent(in)::selection
    integer,optional,intent(in)::max_iter
    real(dp),optional,intent(in)::sigma
    integer,optional,intent(in)::ncv
    character(2)::which
    real(dp),allocatable::resid(:),v(:,:),workd(:),workl(:)
    logical,allocatable::selected(:)
    integer::basis_size,lworkl,ido,iparam(11),ipntr(11),first,last
    real(dp)::tolerance,shift
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call require(n>1.and.k>0.and.k<n,'ARPACK requires 0 < k < dimension')
    call require(size(initial)==n,'ARPACK initial-vector length mismatch')
    call require(all(ieee_is_finite(initial)),'ARPACK initial vector must be finite')
    call require(ieee_is_finite(tol),'ARPACK tolerance must be finite')
    call require(tol>=0,'ARPACK tolerance must be nonnegative')
    call require(n<=huge(n)/10.and.k<=(huge(k)-1)/2,'ARPACK dimensions exceed native index range')
    which='LM'
    if(present(selection))then
      call require(selection=='LM'.or.selection=='LA','unsupported ARPACK eigenvalue selection')
      which=selection
    end if
    if(present(max_iter))call require(max_iter>0,'ARPACK max_iter must be positive')
    shift=0
    if(present(sigma))then
      call require(ieee_is_finite(sigma),'ARPACK sigma must be finite')
      shift=sigma
    end if
    basis_size=min(n,max(2*k+1,20))
    if(present(ncv))then
      call require(ncv>k.and.ncv<=n,'ARPACK requires k < ncv <= dimension')
      basis_size=ncv
    end if
    call require(int(basis_size,int64)*(basis_size+8_int64)<=huge(0),'ARPACK projected workspace exceeds native index range')
    call require(int(n,int64)*basis_size<=huge(0),'ARPACK basis exceeds native index range')
    lworkl=basis_size*(basis_size+8)
    allocate(resid(n),v(n,basis_size),workd(3*n),workl(lworkl),selected(basis_size),values(k),vectors(n,k))
    resid=initial;v=0;workd=0;workl=0;selected=.false.;values=0;vectors=0
    iparam=0;ipntr=0;iparam(1)=1;iparam(3)=10*n;iparam(7)=1
    if(present(sigma))iparam(7)=3
    if(present(max_iter))iparam(3)=max_iter
    ido=0;info=1;tolerance=tol
    ! ARPACK uses saved iteration state. Calls must be serialized in a process.
    debug_controls=0;debug_controls(1)=6;debug_controls(2)=-3
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    do
      call fsk_arpack_dsaupd(ido,'I',n,which,k,tolerance,resid,basis_size,v,n,iparam,ipntr,workd,workl,lworkl,info)
      if(ido==99)exit
      if(ido==-1.or.ido==1.or.ido==2)then
        first=ipntr(1);last=ipntr(2)
        if(present(sigma).and.ido==1)first=ipntr(3)
        call require(first>=1.and.first+n-1<=size(workd),'ARPACK invalid input work pointer')
        call require(last>=1.and.last+n-1<=size(workd),'ARPACK invalid output work pointer')
        if(ido==2)then
          workd(last:last+n-1)=workd(first:first+n-1)
        else
          call operator(workd(first:first+n-1),workd(last:last+n-1))
          if(present(sigma))then
            if(.not.all(ieee_is_finite(workd(last:last+n-1))))then
              info=-9998;exit
            end if
          else
            call require(all(ieee_is_finite(workd(last:last+n-1))),'ARPACK operator returned nonfinite values')
          end if
        end if
      else
        info=-9999;exit
      end if
    end do
    if(info==0)call fsk_arpack_dseupd(.true.,'A',selected,values,vectors,n,shift,'I',n,which,k, &
      tolerance,resid,basis_size,v,n,iparam,ipntr,workd,workl,lworkl,info)
    if(present(iterations))iterations=iparam(3)
    if(present(applications))applications=iparam(9)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
end module
