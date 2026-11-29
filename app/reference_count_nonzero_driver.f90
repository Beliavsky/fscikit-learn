program reference_count_nonzero_driver
  use sklearn_sparse_counts,only:count_nonzero
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  integer::cases,icase,axis,nr,nc,nnz,tag,ns,layout,threads
  integer,allocatable::ptr(:),cols(:)
  integer(int64),allocatable::bits(:),imag(:)
  real(dp),allocatable::data(:)
  class(*),allocatable,target::weights(:),storage(:)
  class(*),pointer::view(:)
  class(*),allocatable::out(:),scalar
  type(csr_matrix)::x
  character(32)::guard
  if(command_argument_count()>0)then
    call get_command_argument(1,guard)
    x=csr_from_arrays(1,1,[1,2],[2],[1._dp]);call count_nonzero(x,scalar)
    error stop 'invalid CSR accepted'
  end if
  read(*,*)cases
  do icase=1,cases
    read(*,*)axis,nr,nc,nnz,tag,ns,layout,threads
    allocate(ptr(nr+1),cols(nnz),data(nnz),bits(nnz));read(*,*)ptr;read(*,*)cols;read(*,*)bits
    data=transfer(bits,data);x=csr_from_arrays(nr,nc,ptr,cols,data);deallocate(bits)
    if(tag>=0)then
      allocate(bits(ns));read(*,*)bits
      if(tag>=7)then
        allocate(imag(ns));read(*,*)imag
      end if
      select case(tag)
      case(0);allocate(real(dp)::weights(ns));select type(weights)
      type is(real(dp))
        weights=transfer(bits,weights)
      end select
      case(1);allocate(real(real32)::weights(ns));select type(weights)
      type is(real(real32))
        weights=transfer(int(bits),weights)
      end select
      case(2);allocate(integer::weights(ns));select type(weights)
      type is(integer)
        weights=int(bits,kind(weights))
      end select
      case(3);allocate(integer(int64)::weights(ns));select type(weights)
      type is(integer(int64))
        weights=int(bits,kind(weights))
      end select
      case(4);allocate(logical::weights(ns));select type(weights)
      type is(logical)
        weights=bits/=0
      end select
      case(5);allocate(integer(int8)::weights(ns));select type(weights)
      type is(integer(int8))
        weights=int(bits,kind(weights))
      end select
      case(6);allocate(integer(int16)::weights(ns));select type(weights)
      type is(integer(int16))
        weights=int(bits,kind(weights))
      end select
      case(7);allocate(complex(dp)::weights(ns));select type(weights)
      type is(complex(dp))
        weights=cmplx(transfer(bits,[0._dp]),transfer(imag,[0._dp]),kind=dp)
      end select
      case(8);allocate(complex(real32)::weights(ns));select type(weights)
      type is(complex(real32))
        weights=cmplx(transfer(int(bits),[0._real32]), &
          transfer(int(imag),[0._real32]),kind=real32)
      end select
      end select
      if(layout==0.or.ns==0)then
        view=>weights
      else
        allocate(storage(2*ns),mold=weights)
        select type(storage)
        type is(real(dp));select type(weights)
        type is(real(dp))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(real(real32));select type(weights)
        type is(real(real32))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(integer);select type(weights)
        type is(integer)
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(integer(int64));select type(weights)
        type is(integer(int64))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(logical);select type(weights)
        type is(logical)
          storage=.true.
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(integer(int8));select type(weights)
        type is(integer(int8))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(integer(int16));select type(weights)
        type is(integer(int16))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(complex(dp));select type(weights)
        type is(complex(dp))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        type is(complex(real32));select type(weights)
        type is(complex(real32))
          storage=77
          if(layout==1)then
            storage(1:2*ns:2)=weights
          else
            storage(2*ns:1:-2)=weights
          end if
        end select
        end select
        if(layout==1)then
          view=>storage(1:2*ns:2)
        else
          view=>storage(2*ns:1:-2)
        end if
      end if
    end if
    if(axis==9)then
      if(tag<0)then
        if(threads<0)then
          call count_nonzero(x,scalar)
        else
          call count_nonzero(x,scalar,blas_threads=threads)
        end if
      else
        if(threads<0)then
          call count_nonzero(x,scalar,view)
        else
          call count_nonzero(x,scalar,view,threads)
        end if
      end if
    else
      if(tag<0)then
        call count_nonzero(x,out,axis)
      else
        call count_nonzero(x,out,axis,view)
      end if
    end if
    print *,'case',icase
    if(axis==9)then
      call emit_scalar(scalar);deallocate(scalar)
    else
      call emit(out);deallocate(out)
    end if
    call require(all(x%indptr==ptr).and.all(x%indices==cols),'count CSR metadata changed')
    call require(all(transfer(x%data,[0_int64])==transfer(data,[0_int64])),'count CSR data bits changed')
    print *,'unchanged_CSR',x%n_rows,x%n_cols,x%nnz()

    if(tag>=0)then
      select type(view)
      type is(real(dp));select type(weights)
      type is(real(dp));call require(all(transfer(view,[0_int64])==transfer(weights,[0_int64])),'count weight input changed')
      end select
      type is(real(real32));select type(weights)
      type is(real(real32));call require(all(transfer(view,[0])==transfer(weights,[0])),'count weight input changed')
      end select
      type is(integer);select type(weights)
      type is(integer);call require(all(view==weights),'count weight input changed')
      end select
      type is(integer(int64));select type(weights)
      type is(integer(int64));call require(all(view==weights),'count weight input changed')
      end select
      type is(logical);select type(weights)
      type is(logical);call require(all(view.eqv.weights),'count weight input changed')
      end select
      type is(integer(int8));select type(weights)
      type is(integer(int8));call require(all(view==weights),'count weight input changed')
      end select
      type is(integer(int16));select type(weights)
      type is(integer(int16));call require(all(view==weights),'count weight input changed')
      end select
      type is(complex(dp));select type(weights)
      type is(complex(dp));call require(all(transfer(view,[0_int64])==transfer(weights,[0_int64])),'count weight input changed')
      end select
      type is(complex(real32));select type(weights)
      type is(complex(real32));call require(all(transfer(view,[0])==transfer(weights,[0])),'count weight input changed')
      end select
      end select
      print *,'unchanged_weights',tag,size(view)
      nullify(view)
      deallocate(weights,bits)
      if(allocated(storage))deallocate(storage)
      if(allocated(imag))deallocate(imag)
    end if
    deallocate(ptr,cols,data)
  end do
contains
  subroutine emit_scalar(a)
    class(*),intent(in)::a
    select type(a)
    type is(real(dp));call emit([a])
    type is(integer);call emit([a])
    type is(integer(int64));call emit([a])
    type is(complex(dp));call emit([a])
    end select
  end subroutine
  subroutine emit(a)
    class(*),intent(in)::a(:)
    select type(a)
    type is(real(dp));print *,'values',0,size(a)
      print *,transfer(a,[0_int64])
    type is(real(real32));print *,'values',1,size(a)
      print *,transfer(a,[0])
    type is(integer);print *,'values',2,size(a)
      print *,a
    type is(integer(int64));print *,'values',3,size(a)
      print *,a
    type is(logical);print *,'values',4,size(a)
      print *,merge(1,0,a)
    type is(integer(int8));print *,'values',5,size(a)
      print *,a
    type is(integer(int16));print *,'values',6,size(a)
      print *,a
    type is(complex(dp));print *,'values',7,size(a)
      print *,transfer(real(a,dp),[0_int64]);print *,transfer(aimag(a),[0_int64])
    type is(complex(real32));print *,'values',8,size(a)
      print *,transfer(real(a,real32),[0]);print *,transfer(aimag(a),[0])
    end select
  end subroutine
end program
