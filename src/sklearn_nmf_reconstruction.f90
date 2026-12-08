! NMF reconstruction: sklearn 1.6.1 decomposition/_nmf.py _BaseNMF.
! Original MIT rank/storage adapters; retained sklearn BSD attribution.
module sklearn_nmf_reconstruction
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,validate_compressed_storage
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::nmf_reconstruct
 interface nmf_reconstruct
  module procedure reconstruct_r1
  module procedure reconstruct_r2
  module procedure reconstruct_r3
  module procedure reconstruct_r4
  module procedure reconstruct_r5
  module procedure reconstruct_r6
  module procedure reconstruct_r7
  module procedure reconstruct_r8
  module procedure reconstruct_r9
  module procedure reconstruct_r10
  module procedure reconstruct_r11
  module procedure reconstruct_r12
  module procedure reconstruct_r13
  module procedure reconstruct_r14
  module procedure reconstruct_r15
  module procedure reconstruct_csr,reconstruct_csc
 end interface
contains
 function reconstruct_r1(codes,components)result(x)
  real(dp),intent(in)::codes(:),components(:,:)
  real(dp),allocatable::x(:)
  integer::dims(1)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(1)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:0),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(1)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r2(codes,components)result(x)
  real(dp),intent(in)::codes(:,:),components(:,:)
  real(dp),allocatable::x(:,:)
  integer::dims(2)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(2)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:1),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(2)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r3(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:)
  integer::dims(3)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(3)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:2),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(3)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r4(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:)
  integer::dims(4)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(4)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:3),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(4)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r5(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:)
  integer::dims(5)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(5)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:4),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(5)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r6(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:)
  integer::dims(6)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(6)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:5),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(6)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r7(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:)
  integer::dims(7)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(7)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:6),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(7)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r8(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:)
  integer::dims(8)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(8)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:7),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(8)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r9(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:)
  integer::dims(9)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(9)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:8),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(9)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r10(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:)
  integer::dims(10)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(10)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:9),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(10)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r11(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:)
  integer::dims(11)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(11)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:10),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(11)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r12(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:)
  integer::dims(12)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(12)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:11),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(12)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r13(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:)
  integer::dims(13)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(13)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:12),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(13)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r14(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
  integer::dims(14)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(14)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:13),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(14)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_r15(codes,components)result(x)
  real(dp),intent(in)::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:),components(:,:)
  real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
  integer::dims(15)
  integer(int64)::rows
  type(ieee_status_type)::status
  dims=shape(codes)
  call require(dims(15)==size(components,1),'NMF inverse component count mismatch')
  rows=product(int(dims(:14),int64))
  call require(rows<=int(huge(1),int64),'NMF inverse batch size exceeds native range')
  dims(15)=size(components,2)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  x=reshape(matmul(reshape(codes,[int(rows),size(components,1)]),components),dims)
  call ieee_set_status(status)
 end function
 function reconstruct_csr(codes,components)result(x)
  type(csr_matrix),intent(in)::codes
  real(dp),intent(in)::components(:,:)
  real(dp),allocatable::x(:,:)
  integer::i,j,k,column
  type(ieee_status_type)::status
  call validate_compressed_storage(codes%n_rows,codes%n_cols,codes%indptr,codes%indices,codes%data)
  call require(codes%n_cols==size(components,1),'NMF inverse component count mismatch')
  allocate(x(codes%n_rows,size(components,2)));x=0
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  do i=1,codes%n_rows
   do k=codes%indptr(i),codes%indptr(i+1)-1
    do j=1,size(components,2)
     x(i,j)=x(i,j)+codes%data(k)*components(codes%indices(k),j)
    end do
   end do
  end do
  call ieee_set_status(status)
 end function
 function reconstruct_csc(codes,components)result(x)
  type(csc_matrix),intent(in)::codes
  real(dp),intent(in)::components(:,:)
  real(dp),allocatable::x(:,:)
  integer::i,j,k,column
  type(ieee_status_type)::status
  call validate_compressed_storage(codes%n_cols,codes%n_rows,codes%indptr,codes%indices,codes%data)
  call require(codes%n_cols==size(components,1),'NMF inverse component count mismatch')
  allocate(x(codes%n_rows,size(components,2)));x=0
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  do column=1,codes%n_cols
   do k=codes%indptr(column),codes%indptr(column+1)-1
    i=codes%indices(k)
    do j=1,size(components,2)
     x(i,j)=x(i,j)+codes%data(k)*components(column,j)
    end do
   end do
  end do
  call ieee_set_status(status)
 end function
end module
