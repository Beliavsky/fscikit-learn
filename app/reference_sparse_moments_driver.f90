program reference_sparse_moments_driver
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  integer::cases,icase,mode,axis,nr,nc,nnz,wm,nw,nt,ns,r,stat_size
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:),weights(:),lm(:),lv(:),mean(:),var(:),n(:)
  class(*),allocatable::last(:)
  type(csr_matrix)::x
  integer(int64),allocatable::bits(:)
  character(32)::guard
  if(command_argument_count()>0)then
    call get_command_argument(1,guard)
    select case(trim(guard))
    case('short_batch_weights')
      x=csr_from_arrays(3,1,[1,2,2,2],[1],[2._dp])
      call mean_variance_axis(x,0,mean,var,weights=[1._dp])
    case('invalid_csr')
      x=csr_from_arrays(1,1,[1,2],[2],[1._dp])
      call mean_variance_axis(x,0,mean,var)
    case default;error stop 'unknown guard'
    end select
    error stop 'native guard unexpectedly accepted'
  end if
  read(*,*)cases
  do icase=1,cases
    read(*,*)mode,axis,nr,nc,nnz,wm,nw,nt,ns,stat_size
    allocate(ptr(nr+1),cols(nnz));read(*,*)ptr;read(*,*)cols
    call read_real(nnz,data);x=csr_from_arrays(nr,nc,ptr,cols,data)
    if(wm>0)call read_real(nw,weights)
    if(mode==1)then
      call read_real(stat_size,lm);call read_real(stat_size,lv)
      allocate(bits(ns));read(*,*)bits
      select case(nt)
      case(0,1);allocate(real(dp)::last(ns));select type(last)
        type is(real(dp));last=transfer(bits,last)
        end select
      case(2);allocate(integer(int64)::last(ns));select type(last)
        type is(integer(int64));last=bits
        end select
      case(3);allocate(integer::last(ns));select type(last)
        type is(integer);last=int(bits)
        end select
      case(4);allocate(logical::last(ns));select type(last)
        type is(logical);last=bits/=0
        end select
      case(5);allocate(real(real32)::last(ns));select type(last)
        type is(real(real32));last=transfer(int(bits),last)
        end select
      case(6);allocate(integer(int8)::last(ns));select type(last)
        type is(integer(int8));last=int(bits,int8)
        end select
      case(7);allocate(integer(int16)::last(ns));select type(last)
        type is(integer(int16));last=int(bits,int16)
        end select
      end select
      if(nt==0)then
        select type(last)
        type is(real(dp))
          if(wm==0)then
            call incr_mean_variance_axis(x,axis,lm,lv,last(1),mean,var,n)
          else if(wm==1)then
            call incr_mean_variance_axis(x,axis,lm,lv,last(1),mean,var,n,weights)
          else
            call incr_mean_variance_axis(x,axis,lm,lv,last(1),mean,var,n,weights(1))
          end if
        end select
      else
        if(wm==0)then
          call incr_mean_variance_axis(x,axis,lm,lv,last,mean,var,n)
        else if(wm==1)then
          call incr_mean_variance_axis(x,axis,lm,lv,last,mean,var,n,weights)
        else
          call incr_mean_variance_axis(x,axis,lm,lv,last,mean,var,n,weights(1))
        end if
      end if
    else
      if(wm==0)then
        call mean_variance_axis(x,axis,mean,var,sum_weights=n)
      else
        call mean_variance_axis(x,axis,mean,var,weights,n)
      end if
    end if
    print *,'case',icase
    call emit(mean);call emit(var);call emit(n)
    if(mode==1)then
      call emit(lm);call emit(lv);deallocate(lm,lv,last,bits)
    end if
    print *,x%indptr;print *,x%indices;call emit(x%data)
    deallocate(ptr,cols,data)
    if(allocated(weights))deallocate(weights)
  end do
contains
  subroutine read_real(n,a)
    integer,intent(in)::n
    real(dp),allocatable,intent(out)::a(:)
    integer(int64),allocatable::bits(:)
    allocate(bits(n),a(n));read(*,*)bits;a=transfer(bits,a)
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:)
    print *,size(a)
    print *,transfer(a,[0_int64])
  end subroutine
end program
