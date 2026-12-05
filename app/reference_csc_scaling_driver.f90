program reference_csc_scaling_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_sparse_operations,only:inplace_column_scale,inplace_row_scale
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int64
  implicit none
  type(csc_matrix)::x
  integer::u,v,slots,axis,dtype,count
  real(dp),allocatable::r64(:)
  real(real32),allocatable::r32(:)
  integer,allocatable::i32(:)
  integer(int64),allocatable::i64(:)
  integer(int8),allocatable::i8(:)
  integer(int16),allocatable::i16(:)
  complex(dp),allocatable::z(:)
  logical,allocatable::bits(:)
  character(1),allocatable::text(:)
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)x%n_rows,x%n_cols,slots,axis,dtype,count
  allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
  if(slots>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  select case(dtype)
  case(0)
    allocate(r64(count));if(count>0)read(u,*)r64
    call apply(r64)
  case(1)
    allocate(r32(count));if(count>0)read(u,*)r32
    call apply(r32)
  case(2)
    allocate(i32(count));if(count>0)read(u,*)i32
    call apply(i32)
  case(3)
    allocate(i64(count));if(count>0)read(u,*)i64
    call apply(i64)
  case(4)
    allocate(i8(count));if(count>0)read(u,*)i8
    call apply(i8)
  case(5)
    allocate(i16(count));if(count>0)read(u,*)i16
    call apply(i16)
  case(6)
    allocate(i32(count),bits(count));if(count>0)read(u,*)i32
    bits=i32/=0;call apply(bits)
  case(7)
    allocate(z(count));if(count>0)read(u,*)z
    call apply(z)
  case(8)
    allocate(text(count));text='1';call apply(text)
  end select
  write(v,*)size(x%data),x%nnz();write(v,*)x%indptr;write(v,*)x%indices
  write(v,'(*(es26.17e3,1x))')x%data
contains
  subroutine apply(scale)
    class(*),intent(in)::scale(:)
    if(axis==0)then
      call inplace_column_scale(x,scale)
    else
      call inplace_row_scale(x,scale)
    end if
  end subroutine
end program
