program reference_numeric_extmath_driver
  use sklearn_numeric_extmath,only:row_norms,squared_norm,softmax,softmax_inplace
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  implicit none
  real(dp),allocatable::x(:,:),y(:,:),v(:),tensor(:,:,:),data(:)
  integer,allocatable::indptr(:),indices(:)
  type(csr_matrix)::csr
  integer::op,n,m,k,count
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('empty_columns');allocate(x(3,0));y=softmax(x);error stop 'zero columns accepted'
  case('empty_both');allocate(x(0,0));call softmax_inplace(x);error stop 'zero columns accepted'
  case('csr_pointer');csr=csr_from_arrays(1,1,[1,3],[1],[1._dp]);v=row_norms(csr)
  case('csr_column');csr=csr_from_arrays(1,1,[1,2],[2],[1._dp]);v=row_norms(csr)
  end select
  read(*,*)op,n,m,k,count
  select case(op)
  case(0,2,5,6)
    allocate(x(n,m));if(size(x)>0)read(*,*)x
    select case(op)
    case(0)
      call emit('norm',row_norms(x));call emit('square',row_norms(x,.true.))
    case(2);call emit('value',[squared_norm(x)])
    case(5);y=softmax(x);call emit('value',reshape(y,[size(y)]))
    case(6);call softmax_inplace(x);call emit('value',reshape(x,[size(x)]))
    end select
    call emit('input',reshape(x,[size(x)]))
  case(1)
    allocate(v(n));if(n>0)read(*,*)v
    call emit('value',[squared_norm(v)]);call emit('input',v)
  case(3)
    allocate(tensor(n,m,k));if(size(tensor)>0)read(*,*)tensor
    call emit('value',[squared_norm(tensor)]);call emit('input',reshape(tensor,[size(tensor)]))
  case(4)
    allocate(v(1));read(*,*)v
    call emit('value',[squared_norm(v(1))]);call emit('input',v)
  case(7)
    allocate(indptr(n+1),indices(count),data(count));read(*,*)indptr
    if(count>0)then
      read(*,*)indices;read(*,*)data
    end if
    csr=csr_from_arrays(n,m,indptr,indices,data)
    call emit('norm',row_norms(csr));call emit('square',row_norms(csr,.true.))
    call emit('input',csr%data)
    print *,'indptr',size(csr%indptr);print *,csr%indptr
    print *,'indices',size(csr%indices);if(size(csr%indices)>0)print *,csr%indices
  case default;error stop 'unknown numeric extmath operation'
  end select
contains
  subroutine emit(label,values)
    character(*),intent(in)::label
    real(dp),intent(in)::values(:)
    print *,label,size(values)
    if(size(values)>0)print '(*(es25.16e3,1x))',values
  end subroutine
end program
