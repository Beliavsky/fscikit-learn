program reference_public_kernels_driver
  use sklearn_metrics,only:rbf_kernel,polynomial_kernel,sigmoid_kernel
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:real32,int64,int8,int16
  use,intrinsic::ieee_exceptions
  implicit none
  type::parameter_value
    integer::rank=-99
    class(*),allocatable::s,v(:),m(:,:),t(:,:,:)
  end type
  type(csr_matrix),target::x,y
  type(parameter_value)::pd,pg,pc
  real(dp),allocatable,target::a(:,:),b(:,:),z(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  integer::count,i,ident,storage,kernel
  read(*,*)count
  do i=1,count
    read(*,*)ident,storage,kernel;call read_csr(x);call read_csr(y)
    call read_parameter(pd);call read_parameter(pg);call read_parameter(pc)
    if(storage==1.or.storage==4)b=y%to_dense()
    if(storage==2.or.storage==4.or.storage==5.or.storage==7)a=x%to_dense()
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(ident,2)==0)
    call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
    select case(pd%rank)
    case(-99);call with_degree()
    case(0);call with_degree(pd%s)
    case(1);call with_degree(pd%v)
    case(2);call with_degree(pd%m)
    case(3);call with_degree(pd%t)
    end select
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
    call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'public kernel IEEE state changed')
    print *,'case',ident;print *,'shape',shape(z);print *,'kernel',z
    call emit('x',x);call emit('y',y)
    call emit_parameter('degree',pd);call emit_parameter('gamma',pg);call emit_parameter('coef0',pc)
  end do
contains
  subroutine with_degree(d)
    class(*),optional,intent(in)::d(..)
    select case(pg%rank)
    case(-99);call with_gamma(d)
    case(0);call with_gamma(d,pg%s)
    case(1);call with_gamma(d,pg%v)
    case(2);call with_gamma(d,pg%m)
    case(3);call with_gamma(d,pg%t)
    end select
  end subroutine
  subroutine with_gamma(d,g)
    class(*),optional,intent(in)::d(..),g(..)
    select case(pc%rank)
    case(-99);call invoke(d,g)
    case(0);call invoke(d,g,pc%s)
    case(1);call invoke(d,g,pc%v)
    case(2);call invoke(d,g,pc%m)
    case(3);call invoke(d,g,pc%t)
    end select
  end subroutine
  subroutine invoke(d,g,c)
    class(*),optional,intent(in)::d(..),g(..),c(..)
    select case(kernel)
    case(1)
      select case(storage)
      case(0);z=rbf_kernel(x,y,gamma=g)
      case(1);z=rbf_kernel(x,b,gamma=g)
      case(2);z=rbf_kernel(a,y,gamma=g)
      case(3);z=rbf_kernel(x,gamma=g)
      case(4);z=rbf_kernel(a,b,gamma=g)
      case(5);z=rbf_kernel(a,gamma=g)
      case(6);z=rbf_kernel(x,x,gamma=g)
      case(7);z=rbf_kernel(a,a,gamma=g)
      end select
    case(2)
      select case(storage)
      case(0);z=polynomial_kernel(x,y,gamma=g,degree=d,coef0=c)
      case(1);z=polynomial_kernel(x,b,gamma=g,degree=d,coef0=c)
      case(2);z=polynomial_kernel(a,y,gamma=g,degree=d,coef0=c)
      case(3);z=polynomial_kernel(x,gamma=g,degree=d,coef0=c)
      case(4);z=polynomial_kernel(a,b,gamma=g,degree=d,coef0=c)
      case(5);z=polynomial_kernel(a,gamma=g,degree=d,coef0=c)
      case(6);z=polynomial_kernel(x,x,gamma=g,degree=d,coef0=c)
      case(7);z=polynomial_kernel(a,a,gamma=g,degree=d,coef0=c)
      end select
    case(3)
      select case(storage)
      case(0);z=sigmoid_kernel(x,y,gamma=g,coef0=c)
      case(1);z=sigmoid_kernel(x,b,gamma=g,coef0=c)
      case(2);z=sigmoid_kernel(a,y,gamma=g,coef0=c)
      case(3);z=sigmoid_kernel(x,gamma=g,coef0=c)
      case(4);z=sigmoid_kernel(a,b,gamma=g,coef0=c)
      case(5);z=sigmoid_kernel(a,gamma=g,coef0=c)
      case(6);z=sigmoid_kernel(x,x,gamma=g,coef0=c)
      case(7);z=sigmoid_kernel(a,a,gamma=g,coef0=c)
      end select
    end select
  end subroutine
  subroutine read_csr(x)
    type(csr_matrix),intent(out)::x
    integer::nnz
    read(*,*)x%n_rows,x%n_cols,nnz
    allocate(x%indptr(x%n_rows+1),x%indices(nnz),x%data(nnz))
    read(*,*)x%indptr;read(*,*)x%indices;read(*,*)x%data
  end subroutine
  subroutine read_parameter(p)
    type(parameter_value),intent(out)::p
    real(dp),allocatable::rv(:)
    integer(int64),allocatable::iv(:)
    integer::dtype,n,m,k,count
    read(*,*)p%rank,dtype,n,m,k
    if(p%rank==-99)return
    count=n*m*k;if(p%rank==0)count=1
    if(any(dtype==[3,4,5,7,8]))then
      allocate(iv(count));read(*,*)iv
    else
      allocate(rv(count));read(*,*)rv
    end if
    select case(dtype)
    case(1)
      select case(p%rank)
      case(0);allocate(p%s,source=rv(1))
      case(1);allocate(p%v,source=rv)
      case(2);allocate(p%m,source=reshape(rv,[n,m]))
      case(3);allocate(p%t,source=reshape(rv,[n,m,k]))
      end select
    case(2)
      select case(p%rank)
      case(0);allocate(p%s,source=real(rv(1),real32))
      case(1);allocate(p%v,source=real(rv,real32))
      case(2);allocate(p%m,source=reshape(real(rv,real32),[n,m]))
      case(3);allocate(p%t,source=reshape(real(rv,real32),[n,m,k]))
      end select
    case(3)
      select case(p%rank)
      case(0);allocate(p%s,source=int(iv(1)))
      case(1);allocate(p%v,source=int(iv))
      case(2);allocate(p%m,source=reshape(int(iv),[n,m]))
      case(3);allocate(p%t,source=reshape(int(iv),[n,m,k]))
      end select
    case(4)
      select case(p%rank)
      case(0);allocate(p%s,source=iv(1))
      case(1);allocate(p%v,source=iv)
      case(2);allocate(p%m,source=reshape(iv,[n,m]))
      case(3);allocate(p%t,source=reshape(iv,[n,m,k]))
      end select
    case(5)
      select case(p%rank)
      case(0);allocate(p%s,source=iv(1)/=0)
      case(1);allocate(p%v,source=iv/=0)
      case(2);allocate(p%m,source=reshape(iv/=0,[n,m]))
      case(3);allocate(p%t,source=reshape(iv/=0,[n,m,k]))
      end select
    case(6)
      select case(p%rank)
      case(0);allocate(p%s,source=cmplx(rv(1),0._dp,kind=dp))
      case(1);allocate(p%v,source=cmplx(rv,0._dp,kind=dp))
      case(2);allocate(p%m,source=reshape(cmplx(rv,0._dp,kind=dp),[n,m]))
      case(3);allocate(p%t,source=reshape(cmplx(rv,0._dp,kind=dp),[n,m,k]))
      end select
    case(7)
      select case(p%rank)
      case(0);allocate(p%s,source=int(iv(1),int8))
      case(1);allocate(p%v,source=int(iv,int8))
      case(2);allocate(p%m,source=reshape(int(iv,int8),[n,m]))
      case(3);allocate(p%t,source=reshape(int(iv,int8),[n,m,k]))
      end select
    case(8)
      select case(p%rank)
      case(0);allocate(p%s,source=int(iv(1),int16))
      case(1);allocate(p%v,source=int(iv,int16))
      case(2);allocate(p%m,source=reshape(int(iv,int16),[n,m]))
      case(3);allocate(p%t,source=reshape(int(iv,int16),[n,m,k]))
      end select
    end select
  end subroutine
  subroutine emit(name,x)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::x
    print *,name//'_ptr',x%indptr;print *,name//'_idx',x%indices;print *,name//'_data',x%data
  end subroutine
  subroutine emit_parameter(name,p)
    character(*),intent(in)::name
    type(parameter_value),intent(in)::p
    select case(p%rank)
    case(-99);print *,name
    case(0)
      select type(v=>p%s)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,v
      type is(integer(int64));print *,name,v
      type is(integer(int8));print *,name,v
      type is(integer(int16));print *,name,v
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    case(1)
      select type(v=>p%v)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,v
      type is(integer(int64));print *,name,v
      type is(integer(int8));print *,name,v
      type is(integer(int16));print *,name,v
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    case(2)
      select type(v=>p%m)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,v
      type is(integer(int64));print *,name,v
      type is(integer(int8));print *,name,v
      type is(integer(int16));print *,name,v
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    case(3)
      select type(v=>p%t)
      type is(real(dp));print *,name,v
      type is(real(real32));print *,name,real(v,dp)
      type is(integer);print *,name,v
      type is(integer(int64));print *,name,v
      type is(integer(int8));print *,name,v
      type is(integer(int16));print *,name,v
      type is(logical);print *,name,real(merge(1,0,v),dp)
      end select
    end select
  end subroutine
end program
