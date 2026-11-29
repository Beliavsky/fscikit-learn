program reference_nonnegative_driver
  use sklearn_nonnegative,only:make_nonnegative
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  integer::ncases,icase,tag,rank,n,m,k,tt,count
  integer,allocatable::ptr(:),cols(:)
  class(*),allocatable::input(:),threshold_values(:),threshold,out(:)
  type(csr_matrix)::a,b
  read(*,*)ncases
  do icase=1,ncases
    read(*,*)tag,rank,n,m,k,tt
    if(tt>=0)then
      call read_values(tt,1,threshold_values)
      allocate(threshold,source=threshold_values(1));deallocate(threshold_values)
    end if
    print *,'case',icase
    if(tag==9)then
      read(*,*)count;allocate(ptr(n+1),cols(count))
      read(*,*)ptr;read(*,*)cols
      call read_values(0,count,input)
      select type(input)
      type is(real(dp));a=csr_from_arrays(n,m,ptr,cols,input)
      end select
      call make_nonnegative(a,b,threshold)
      print *,'csr',b%n_rows,b%n_cols,b%nnz()
      print *,b%indptr;print *,b%indices;call write_values(b%data)
      print *,'input';print *,a%indptr;print *,a%indices;call write_values(a%data)
      deallocate(ptr,cols)
    else
      count=n*m*k;call read_values(tag,count,input)
      call dispatch(input,rank,[n,m,k],threshold,out)
      print *,'dense',rank,n,m,k
      call write_values(out);print *,'input';call write_values(input)
      deallocate(out)
    end if
    deallocate(input)
    if(allocated(threshold))deallocate(threshold)
  end do
contains
  subroutine read_values(tag,n,values)
    integer,intent(in)::tag,n
    class(*),allocatable,intent(out)::values(:)
    integer(int64),allocatable::bits(:),imag(:)
    allocate(bits(n));read(*,*)bits
    if(tag>=7)then
      allocate(imag(n));read(*,*)imag
    end if
    select case(tag)
    case(0);allocate(real(dp)::values(n));select type(values)
    type is(real(dp))
      values=transfer(bits,values)
    end select
    case(1);allocate(real(real32)::values(n));select type(values)
    type is(real(real32))
      values=transfer(int(bits,kind(0)),values)
    end select
    case(2);allocate(integer::values(n));select type(values)
    type is(integer)
      values=int(bits,kind(values))
    end select
    case(3);allocate(integer(int64)::values(n));select type(values)
    type is(integer(int64))
      values=int(bits,kind(values))
    end select
    case(4);allocate(logical::values(n));select type(values)
    type is(logical)
      values=bits/=0
    end select
    case(5);allocate(integer(int8)::values(n));select type(values)
    type is(integer(int8))
      values=int(bits,kind(values))
    end select
    case(6);allocate(integer(int16)::values(n));select type(values)
    type is(integer(int16))
      values=int(bits,kind(values))
    end select
    case(7);allocate(complex(dp)::values(n));select type(values)
    type is(complex(dp))
      values=cmplx(transfer(bits,[0._dp]),transfer(imag,[0._dp]),kind=dp)
    end select
    case(8);allocate(complex(real32)::values(n));select type(values)
    type is(complex(real32))
      values=cmplx(transfer(int(bits,kind(0)),[0._real32]), &
      transfer(int(imag,kind(0)),[0._real32]),kind=real32)
    end select
    case default;call require(.false.,'unsupported driver dtype')
    end select
  end subroutine
  subroutine write_values(values)
    class(*),intent(in)::values(:)
    select type(values)
    type is(real(dp));print *,'values',0,size(values)
      print *,transfer(values,[0_int64])
    type is(real(real32));print *,'values',1,size(values)
      print *,transfer(values,[0])
    type is(integer);print *,'values',2,size(values)
      print *,values
    type is(integer(int64));print *,'values',3,size(values)
      print *,values
    type is(logical);print *,'values',4,size(values)
      print *,merge(1,0,values)
    type is(integer(int8));print *,'values',5,size(values)
      print *,values
    type is(integer(int16));print *,'values',6,size(values)
      print *,values
    type is(complex(dp));print *,'values',7,size(values)
      print *,transfer(real(values,dp),[0_int64]);print *,transfer(aimag(values),[0_int64])
    type is(complex(real32));print *,'values',8,size(values)
      print *,transfer(real(values,real32),[0]);print *,transfer(aimag(values),[0])
    end select
  end subroutine
  subroutine dispatch(x,rank,dims,threshold,values)
    class(*),intent(in)::x(:)
    integer,intent(in)::rank,dims(3)
    class(*),optional,intent(in)::threshold
    class(*),allocatable,intent(out)::values(:)
    class(*),allocatable::s,v(:),m(:,:),t(:,:,:)
    select type(x)
    type is(real(dp))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(real(real32))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(integer)
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(integer(int64))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(logical)
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(integer(int8))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(integer(int16))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(complex(dp))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    type is(complex(real32))
      select case(rank)
      case(0);call make_nonnegative(x(1),s,threshold)
      case(1);call make_nonnegative(x,v,threshold)
      case(2);call make_nonnegative(reshape(x,dims(:2)),m,threshold)
      case(3);call make_nonnegative(reshape(x,dims),t,threshold)
      end select
    end select
    select case(rank)
    case(0);select type(s)
    type is(real(dp));allocate(values,source=[s])
    type is(real(real32));allocate(values,source=[s])
    type is(integer);allocate(values,source=[s])
    type is(integer(int64));allocate(values,source=[s])
    type is(logical);allocate(values,source=[s])
    type is(integer(int8));allocate(values,source=[s])
    type is(integer(int16));allocate(values,source=[s])
    type is(complex(dp));allocate(values,source=[s])
    type is(complex(real32));allocate(values,source=[s])
    end select
    case(1);select type(v)
    type is(real(dp));allocate(values,source=v)
    type is(real(real32));allocate(values,source=v)
    type is(integer);allocate(values,source=v)
    type is(integer(int64));allocate(values,source=v)
    type is(logical);allocate(values,source=v)
    type is(integer(int8));allocate(values,source=v)
    type is(integer(int16));allocate(values,source=v)
    type is(complex(dp));allocate(values,source=v)
    type is(complex(real32));allocate(values,source=v)
    end select
    case(2);select type(m)
    type is(real(dp));allocate(values,source=reshape(m,[size(m)]))
    type is(real(real32));allocate(values,source=reshape(m,[size(m)]))
    type is(integer);allocate(values,source=reshape(m,[size(m)]))
    type is(integer(int64));allocate(values,source=reshape(m,[size(m)]))
    type is(logical);allocate(values,source=reshape(m,[size(m)]))
    type is(integer(int8));allocate(values,source=reshape(m,[size(m)]))
    type is(integer(int16));allocate(values,source=reshape(m,[size(m)]))
    type is(complex(dp));allocate(values,source=reshape(m,[size(m)]))
    type is(complex(real32));allocate(values,source=reshape(m,[size(m)]))
    end select
    case(3);select type(t)
    type is(real(dp));allocate(values,source=reshape(t,[size(t)]))
    type is(real(real32));allocate(values,source=reshape(t,[size(t)]))
    type is(integer);allocate(values,source=reshape(t,[size(t)]))
    type is(integer(int64));allocate(values,source=reshape(t,[size(t)]))
    type is(logical);allocate(values,source=reshape(t,[size(t)]))
    type is(integer(int8));allocate(values,source=reshape(t,[size(t)]))
    type is(integer(int16));allocate(values,source=reshape(t,[size(t)]))
    type is(complex(dp));allocate(values,source=reshape(t,[size(t)]))
    type is(complex(real32));allocate(values,source=reshape(t,[size(t)]))
    end select
    end select
  end subroutine
end program
