program reference_safe_square_driver
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  integer::cases,k,tag,rank,mode,n,m,i,j,nnz
  character(32)::guard
  real(dp),allocatable::bad(:),data(:)
  integer,allocatable::ptr(:),cols(:)
  type(csr_matrix)::a,b
  if(command_argument_count()>0)then
    call get_command_argument(1,guard)
    select case(trim(guard))
    case('empty_vector');bad=[real(dp)::];b=csr_from_arrays(1,1,[1,1],[integer::],[real(dp)::]);bad=safe_sqr(bad)
    case('empty_rows');block
      real(dp)::z(0,2)
      call safe_sqr_inplace(z)
    end block
    case('empty_columns');block
      integer::z(2,0)
      call safe_sqr_inplace(z)
    end block
    case('nan');bad=[ieee_value(0._dp,ieee_quiet_nan)];bad=safe_sqr(bad)
    case('inf');bad=[ieee_value(0._dp,ieee_positive_inf)];call safe_sqr_inplace(bad)
    case('bool_inplace');block
      logical::z(2)=.true.
      call safe_sqr_inplace(z)
    end block
    case('csr_empty_rows');a=csr_from_arrays(0,3,[1],[integer::],[real(dp)::]);b=safe_sqr(a)
    case('csr_empty_columns');a=csr_from_arrays(2,0,[1,1,1],[integer::],[real(dp)::]);call safe_sqr_inplace(a)
    case('csr_nan');a=csr_from_arrays(1,2,[1,2],[1],[ieee_value(0._dp,ieee_quiet_nan)]);b=safe_sqr(a)
    case('csr_inf');a=csr_from_arrays(1,2,[1,2],[1],[ieee_value(0._dp,ieee_positive_inf)]);call safe_sqr_inplace(a)
    case('csr_invalid');a=csr_from_arrays(1,2,[1,2],[3],[1._dp]);b=safe_sqr(a)
    case default;error stop 'unknown safe_sqr guard'
    end select
    error stop 'guard unexpectedly accepted'
  end if
  read(*,*)cases
  do k=1,cases
    read(*,*)tag,rank,mode,n,m
    print *,'case',k
    if(tag==7)then
      read(*,*)nnz;allocate(ptr(n+1),cols(nnz),data(nnz))
      read(*,*)ptr;read(*,*)cols;read(*,*)data
      a=csr_from_arrays(n,m,ptr,cols,data)
      if(mode==0)then
        b=safe_sqr(a)
      else
        call safe_sqr_inplace(a);b=a
      end if
      print *,'csr',b%n_rows,b%n_cols,b%nnz()
      print *,b%indptr;print *,b%indices;print *,b%data
      print *,'input';print *,a%indptr;print *,a%indices;print *,a%data
      deallocate(ptr,cols,data)
    else
      select case(tag)
      case(0);block
        real(dp),allocatable::v(:),x(:,:),store(:,:),vs(:)
        real(dp),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',0,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',0,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(1);block
        real(real32),allocatable::v(:),x(:,:),store(:,:),vs(:)
        real(real32),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',1,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',1,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(2);block
        integer(int8),allocatable::v(:),x(:,:),store(:,:),vs(:)
        integer(int8),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',2,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',2,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(3);block
        integer(int16),allocatable::v(:),x(:,:),store(:,:),vs(:)
        integer(int16),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',3,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',3,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(4);block
        integer,allocatable::v(:),x(:,:),store(:,:),vs(:)
        integer,allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',4,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',4,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(5);block
        integer(int64),allocatable::v(:),x(:,:),store(:,:),vs(:)
        integer(int64),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        read(*,*)v
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=vs(1:2*n:2)
          end if
          call require(all(vs(2:2*n:2)==v(1)),'strided vector surrounding storage')
          print *,'dense',5,rank,n,m
          print *,u
          print *,'input'
          print *,vs(1:2*n:2)
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=store(1:2*n:2,1:2*m:2)
          end if
          call require(all(store(2:2*n:2,:)==v(1)),'strided rows')
          call require(all(store(:,2:2*m:2)==v(1)),'strided columns')
          print *,'dense',5,rank,n,m
          print *,y
          print *,'input'
          print *,store(1:2*n:2,1:2*m:2)
        end if
      end block
      case(6);block
        logical,allocatable::v(:),x(:,:),store(:,:),vs(:)
        integer(int8),allocatable::u(:),y(:,:)
        integer,allocatable::bits(:)
        allocate(v(n*m))
        allocate(bits(n*m));read(*,*)bits;v=bits/=0
        if(rank==1)then
          allocate(vs(2*n));vs=v(1);vs(1:2*n:2)=v
          if(mode==0)then
            u=safe_sqr(vs(1:2*n:2))
          else
            call safe_sqr_inplace(vs(1:2*n:2))
            u=int(merge(1,0,vs(1:2*n:2)),int8)
          end if
          call require(all(vs(2:2*n:2).eqv.v(1)),'strided vector surrounding storage')
          print *,'dense',2,rank,n,m
          print *,u
          print *,'input'
          print *,merge(1,0,vs(1:2*n:2))
        else
          x=reshape(v,[n,m]);allocate(store(2*n,2*m));store=v(1);store(1:2*n:2,1:2*m:2)=x
          if(mode==0)then
            y=safe_sqr(store(1:2*n:2,1:2*m:2))
          else
            call safe_sqr_inplace(store(1:2*n:2,1:2*m:2))
            y=int(merge(1,0,store(1:2*n:2,1:2*m:2)),int8)
          end if
          call require(all(store(2:2*n:2,:).eqv.v(1)),'strided rows')
          call require(all(store(:,2:2*m:2).eqv.v(1)),'strided columns')
          print *,'dense',2,rank,n,m
          print *,y
          print *,'input'
          print *,merge(1,0,store(1:2*n:2,1:2*m:2))
        end if
      end block
      case default;error stop 'unknown safe_sqr dtype'
      end select
    end if
  end do
end program
