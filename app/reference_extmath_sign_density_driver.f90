program reference_extmath_sign_density_driver
  use sklearn_numeric_extmath,only:svd_flip,density
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  real(dp),allocatable::u(:,:),v(:,:)
  class(*),allocatable::data(:,:,:)
  type(csr_matrix)::csr
  real(dp)::value
  integer::cases,index,mode,n,k,rows,m,based,hasu,hasv,kind,rank
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('missing_u');allocate(v(2,2));v=1;call svd_flip(v=v)
  case('missing_v');allocate(u(2,2));u=1;call svd_flip(u=u,u_based_decision=.false.)
  case('empty_u');allocate(u(0,2));call svd_flip(u=u)
  case('empty_v');allocate(v(2,0));call svd_flip(v=v,u_based_decision=.false.)
  case('u_broadcast');allocate(u(2,3),v(2,2));u=-1;v=-1;call svd_flip(u,v)
  case('v_broadcast');allocate(u(2,2),v(3,2));u=-1;v=-1;call svd_flip(u,v,.false.)
  case('empty_dense');value=density([real(dp)::])
  case('empty_tensor');value=density(reshape([real(dp)::],[2,0,3]))
  case('empty_csr');csr=csr_from_arrays(0,2,[1],[integer::],[real(dp)::]);value=density(csr)
  end select
  if(len_trim(arg)>0)error stop 'invalid sign/density input accepted'
  read(*,*)cases
  do index=1,cases
    read(*,*)mode
    select case(mode)
    case(0)
      read(*,*)n,k,rows,m,based,hasu,hasv
      if(hasu/=0)then
        allocate(u(n,k));if(size(u)>0)read(*,*)u
      end if
      if(hasv/=0)then
        allocate(v(rows,m));if(size(v)>0)read(*,*)v
      end if
      if(hasu/=0.and.hasv/=0)then
        call svd_flip(u,v,based/=0)
      else if(hasu/=0)then
        call svd_flip(u=u,u_based_decision=based/=0)
      else if(hasv/=0)then
        call svd_flip(v=v,u_based_decision=based/=0)
      else
        call svd_flip(u_based_decision=based/=0)
      end if
      print *,'svd',index
      if(allocated(u))then
        call emit('u',reshape(u,[size(u)]));deallocate(u)
      else
        call emit('u',[real(dp)::])
      end if
      if(allocated(v))then
        call emit('v',reshape(v,[size(v)]));deallocate(v)
      else
        call emit('v',[real(dp)::])
      end if
    case(1)
      read(*,*)kind,rank,n,m,k
      select case(kind)
      case(0);allocate(real(dp)::data(n,m,k))
      case(1);allocate(real(real32)::data(n,m,k))
      case(2);allocate(integer::data(n,m,k))
      case(3);allocate(integer(int64)::data(n,m,k))
      case(4);allocate(logical::data(n,m,k))
      case(5);allocate(integer(int8)::data(n,m,k))
      case(6);allocate(integer(int16)::data(n,m,k))
      case(7);allocate(complex(dp)::data(n,m,k))
      case(8);allocate(complex(real32)::data(n,m,k))
      case default;error stop 'unknown density dtype'
      end select
      if(size(data)>0)then
        select type(data)
        type is(real(dp));read(*,*)data
        type is(real(real32));read(*,*)data
        type is(integer);read(*,*)data
        type is(integer(int64));read(*,*)data
        type is(logical);read(*,*)data
        type is(integer(int8));read(*,*)data
        type is(integer(int16));read(*,*)data
        type is(complex(dp));read(*,*)data
        type is(complex(real32));read(*,*)data
        end select
      end if
      select case(rank)
      case(0);value=density(data(1,1,1))
      case(1);value=density(data(:,1,1))
      case(2);value=density(data(:,:,1))
      case(3);value=density(data)
      end select
      print *,'density',index
      call emit('value',[value]);print *,'input',size(data)
      select type(data)
      type is(real(dp));print '(*(es25.16e3,1x))',data
      type is(real(real32));print '(*(es25.16e3,1x))',real(data,dp)
      type is(integer);print *,data
      type is(integer(int64));print *,data
      type is(logical);print *,merge(1,0,data)
      type is(integer(int8));print *,data
      type is(integer(int16));print *,data
      type is(complex(dp))
        print '(*(es25.16e3,1x))',real(data,dp);print '(*(es25.16e3,1x))',aimag(data)
      type is(complex(real32))
        print '(*(es25.16e3,1x))',real(data,dp);print '(*(es25.16e3,1x))',real(aimag(data),dp)
      end select
      deallocate(data)
    case(2)
      block
        integer,allocatable::pointers(:),columns(:)
        real(dp),allocatable::values(:)
        integer::nnz
        read(*,*)n,m,nnz;allocate(pointers(n+1),columns(nnz),values(nnz));read(*,*)pointers
        if(nnz>0)then
          read(*,*)columns;read(*,*)values
        end if
        csr=csr_from_arrays(n,m,pointers,columns,values);value=density(csr)
        print *,'csr',index;call emit('value',[value]);call emit('data',csr%data)
        print *,'indptr',size(csr%indptr);print *,csr%indptr
        print *,'indices',size(csr%indices);if(size(csr%indices)>0)print *,csr%indices
      end block
    case(3)
      print *,'none',index;call emit('value',[density()])
    end select
  end do
contains
  subroutine emit(label,values)
    character(*),intent(in)::label
    real(dp),intent(in)::values(:)
    print *,label,size(values)
    if(size(values)>0)print '(*(es25.16e3,1x))',values
  end subroutine
end program
