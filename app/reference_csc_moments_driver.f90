program reference_csc_moments_driver
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  integer::u,v,cases,icase,mode,axis,nr,nc,nnz,wm,nw,nt,ns,r,stat_size
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:),weights(:),lm(:),lv(:),mean(:),var(:),n(:)
  class(*),allocatable::last(:)
  type(csc_matrix)::x
  integer(int64),allocatable::bits(:)
  character(1024)::path
  call get_command_argument(1,path)
  if(trim(path)=='short_batch_weights')then
    x=csc_from_arrays(3,1,[1,2],[1],[2._dp])
    call mean_variance_axis(x,0,mean,var,weights=[1._dp])
    error stop 'short weight guard accepted'
  else if(trim(path)=='invalid_csc')then
    x=csc_from_arrays(1,1,[1,2],[1],[1._dp]);x%indices(1)=2
    call mean_variance_axis(x,0,mean,var)
    error stop 'invalid CSC guard accepted'
  end if
  open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)cases
  do icase=1,cases
    read(u,*)mode,axis,nr,nc,nnz,wm,nw,nt,ns,stat_size
    allocate(ptr(nc+1),cols(nnz));read(u,*)ptr;read(u,*)cols
    call read_real(nnz,data);x=csc_from_arrays(nr,nc,ptr,cols,data)
    if(wm>0)call read_real(nw,weights)
    if(mode==1)then
      call read_real(stat_size,lm);call read_real(stat_size,lv)
      allocate(bits(ns));read(u,*)bits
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
    write(v,*)'case',icase
    call emit(mean);call emit(var);call emit(n)
    if(mode==1)then
      call emit(lm);call emit(lv);deallocate(lm,lv,last,bits)
    end if
    write(v,*)x%indptr;write(v,*)x%indices;call emit(x%data)
    deallocate(ptr,cols,data)
    if(allocated(weights))deallocate(weights)
  end do
contains
  subroutine read_real(n,a)
    integer,intent(in)::n
    real(dp),allocatable,intent(out)::a(:)
    integer(int64),allocatable::bits(:)
    allocate(bits(n),a(n));read(u,*)bits;a=transfer(bits,a)
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:)
    write(v,*)size(a)
    write(v,*)transfer(a,[0_int64])
  end subroutine
end program
