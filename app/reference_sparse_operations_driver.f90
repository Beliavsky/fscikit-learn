program reference_sparse_operations_driver
  use sklearn_sparse_operations,only:min_max_axis,inplace_column_scale,inplace_row_scale
  use sklearn_sparse_operations,only:inplace_csr_column_scale,inplace_csr_row_scale
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  integer::cases,k,op,axis,ignore,nr,nc,nnz,tag,ns
  integer,allocatable::ptr(:),cols(:)
  integer(int64),allocatable::bits(:),imag(:)
  real(dp),allocatable::data(:),lo(:),hi(:)
  class(*),allocatable::scale(:)
  type(csr_matrix)::x
  character(32)::guard
  if(command_argument_count()>0)then
    call get_command_argument(1,guard)
    x=csr_from_arrays(1,1,[1,2],[2],[1._dp])
    call min_max_axis(x,0,lo,hi)
    error stop 'invalid CSR accepted'
  end if
  read(*,*)cases
  do k=1,cases
    read(*,*)op,axis,ignore,nr,nc,nnz,tag,ns
    allocate(ptr(nr+1),cols(nnz),bits(nnz),data(nnz));read(*,*)ptr;read(*,*)cols;read(*,*)bits
    data=transfer(bits,data);x=csr_from_arrays(nr,nc,ptr,cols,data);deallocate(bits)
    if(op>0)then
      allocate(bits(ns));read(*,*)bits
      select case(tag)
      case(0);allocate(real(dp)::scale(ns));select type(scale)
        type is(real(dp));scale=transfer(bits,scale)
        end select
      case(1);allocate(real(real32)::scale(ns));select type(scale)
        type is(real(real32));scale=transfer(int(bits),scale)
        end select
      case(2);allocate(integer::scale(ns));select type(scale)
        type is(integer);scale=int(bits)
        end select
      case(3);allocate(integer(int64)::scale(ns));select type(scale)
        type is(integer(int64));scale=bits
        end select
      case(4);allocate(logical::scale(ns));select type(scale)
        type is(logical);scale=bits/=0
        end select
      case(5);allocate(integer(int8)::scale(ns));select type(scale)
        type is(integer(int8));scale=int(bits,int8)
        end select
      case(6);allocate(integer(int16)::scale(ns));select type(scale)
        type is(integer(int16));scale=int(bits,int16)
        end select
      case(7,8)
        allocate(imag(ns));read(*,*)imag
        if(tag==7)then
          allocate(complex(dp)::scale(ns));select type(scale)
          type is(complex(dp));scale=cmplx(transfer(bits,[0._dp]),transfer(imag,[0._dp]),kind=dp)
          end select
        else
          allocate(complex(real32)::scale(ns));select type(scale)
          type is(complex(real32));scale=cmplx(transfer(int(bits),[0._real32]), &
            transfer(int(imag),[0._real32]),kind=real32)
          end select
        end if
        deallocate(imag)
      end select
    end if
    select case(op)
    case(0);call min_max_axis(x,axis,lo,hi,ignore/=0)
    case(1);call inplace_row_scale(x,scale)
    case(2);call inplace_column_scale(x,scale)
    case(3);call inplace_csr_row_scale(x,scale)
    case(4);call inplace_csr_column_scale(x,scale)
    end select
    print *,'case',k
    if(op==0)then
      call emit(lo);call emit(hi)
    end if
    print *,x%nnz();print *,x%indptr;print *,x%indices;call emit(x%data)
    deallocate(ptr,cols,data)
    if(allocated(scale))deallocate(scale,bits)
  end do
contains
  subroutine emit(a)
    real(dp),intent(in)::a(:)
    print *,size(a);print *,transfer(a,[0_int64])
  end subroutine
end program
