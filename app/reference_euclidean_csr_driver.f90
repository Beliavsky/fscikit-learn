program reference_euclidean_csr_driver
  use sklearn_metrics,only:euclidean_distances
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int64
  use,intrinsic::ieee_exceptions
  implicit none
  type::norm_input
    integer::rank=0
    class(*),allocatable::v(:),m(:,:),t(:,:,:)
    real(dp)::scalar=0
  end type
  type(csr_matrix),target::x,y
  type(norm_input)::xh,yh
  real(dp),allocatable,target::a(:,:),b(:,:),d(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  integer::count,i,ident,storage,square
  read(*,*)count
  do i=1,count
    read(*,*)ident,storage,square
    call read_csr(x);call read_csr(y);call read_hint(xh);call read_hint(yh)
    if(storage==1.or.storage==4)b=y%to_dense()
    if(storage==2.or.storage==4.or.storage==5.or.storage==7)a=x%to_dense()
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(ident,2)==0)
    call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
    select case(xh%rank)
    case(0);call with_x()
    case(1);call with_x(xh%v)
    case(2);call with_x(xh%m)
    case(3);call with_x(xh%t)
    case(-1);call with_x(xh%scalar)
    end select
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
    call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'Euclidean IEEE state changed')
    print *,'case',ident;print *,'shape',shape(d);print *,'distance',d
    call emit('x',x);call emit('y',y);call emit_hint('hint_x',xh);call emit_hint('hint_y',yh)
  end do
contains
  subroutine with_x(h)
    class(*),optional,intent(in)::h(..)
    select case(yh%rank)
    case(0);call invoke(h)
    case(1);call invoke(h,yh%v)
    case(2);call invoke(h,yh%m)
    case(3);call invoke(h,yh%t)
    case(-1);call invoke(h,yh%scalar)
    end select
  end subroutine
  subroutine invoke(h,k)
    class(*),optional,intent(in)::h(..),k(..)
    select case(storage)
    case(0);d=euclidean_distances(x,y,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(1);d=euclidean_distances(x,b,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(2);d=euclidean_distances(a,y,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(3);d=euclidean_distances(x,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(4);d=euclidean_distances(a,b,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(5);d=euclidean_distances(a,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(6);d=euclidean_distances(x,x,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    case(7);d=euclidean_distances(a,a,squared=square==1,x_norm_squared=h,y_norm_squared=k)
    end select
  end subroutine
  subroutine read_csr(z)
    type(csr_matrix),intent(out)::z
    integer::nnz
    read(*,*)z%n_rows,z%n_cols,nnz
    allocate(z%indptr(z%n_rows+1),z%indices(nnz),z%data(nnz))
    read(*,*)z%indptr;read(*,*)z%indices;read(*,*)z%data
  end subroutine
  subroutine read_hint(h)
    type(norm_input),intent(out)::h
    real(dp),allocatable::v(:)
    integer::dtype,n,m,count
    read(*,*)h%rank,dtype,n,m
    if(h%rank==0)return
    count=n*m;if(h%rank==-1)count=1
    allocate(v(count));read(*,*)v
    if(h%rank==-1)then
      h%scalar=v(1);return
    end if
    select case(dtype)
    case(1)
      select case(h%rank)
      case(1);allocate(h%v,source=v)
      case(2);allocate(h%m,source=reshape(v,[n,m]))
      case(3);allocate(h%t,source=reshape(v,[n,m,1]))
      end select
    case(2)
      select case(h%rank)
      case(1);allocate(h%v,source=real(v,real32))
      case(2);allocate(h%m,source=reshape(real(v,real32),[n,m]))
      case(3);allocate(h%t,source=reshape(real(v,real32),[n,m,1]))
      end select
    case(3)
      select case(h%rank)
      case(1);allocate(h%v,source=int(v))
      case(2);allocate(h%m,source=reshape(int(v),[n,m]))
      case(3);allocate(h%t,source=reshape(int(v),[n,m,1]))
      end select
    case(4)
      select case(h%rank)
      case(1);allocate(h%v,source=int(v,int64))
      case(2);allocate(h%m,source=reshape(int(v,int64),[n,m]))
      case(3);allocate(h%t,source=reshape(int(v,int64),[n,m,1]))
      end select
    case(5)
      select case(h%rank)
      case(1);allocate(h%v,source=v/=0)
      case(2);allocate(h%m,source=reshape(v/=0,[n,m]))
      case(3);allocate(h%t,source=reshape(v/=0,[n,m,1]))
      end select
    case(6)
      select case(h%rank)
      case(1);allocate(h%v,source=cmplx(v,0._dp,kind=dp))
      case(2);allocate(h%m,source=reshape(cmplx(v,0._dp,kind=dp),[n,m]))
      case(3);allocate(h%t,source=reshape(cmplx(v,0._dp,kind=dp),[n,m,1]))
      end select
    case(7)
      select case(h%rank)
      case(1);allocate(h%v,source=int(v,int8))
      case(2);allocate(h%m,source=reshape(int(v,int8),[n,m]))
      case(3);allocate(h%t,source=reshape(int(v,int8),[n,m,1]))
      end select
    case(8)
      select case(h%rank)
      case(1);allocate(h%v,source=int(v,int16))
      case(2);allocate(h%m,source=reshape(int(v,int16),[n,m]))
      case(3);allocate(h%t,source=reshape(int(v,int16),[n,m,1]))
      end select
    end select
  end subroutine
  subroutine emit(name,z)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::z
    print *,name//'_ptr',z%indptr;print *,name//'_idx',z%indices;print *,name//'_data',z%data
  end subroutine
  subroutine emit_hint(name,h)
    character(*),intent(in)::name
    type(norm_input),intent(in)::h
    if(h%rank==0)then
      print *,name
    else if(h%rank==1)then
      select type(v=>h%v)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,real(v,dp)
      type is(integer(int64));print *,name,real(v,dp)
      type is(integer(int8));print *,name,real(v,dp)
      type is(integer(int16));print *,name,real(v,dp)
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    else if(h%rank==2)then
      select type(v=>h%m)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,real(v,dp)
      type is(integer(int64));print *,name,real(v,dp)
      type is(integer(int8));print *,name,real(v,dp)
      type is(integer(int16));print *,name,real(v,dp)
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    end if
  end subroutine
end program
