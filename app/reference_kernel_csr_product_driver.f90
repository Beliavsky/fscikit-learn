program reference_kernel_csr_product_driver
 use sklearn_common,only:dp,require
 use sklearn_kernel_dispatch,only:pairwise_kernels
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::ieee_exceptions
 implicit none
 type(csr_matrix)::x,y,saved_x,saved_y
 real(dp),allocatable::k(:,:)
 integer::count,id,mode,i,j,nnz
 character(24)::metric
 logical::before(size(ieee_all)),after(size(ieee_all)),halt(size(ieee_all)),halt_after(size(ieee_all))
 read(*,*)count
 do id=1,count
  read(*,*)metric,mode
  call read_csr(x);call read_csr(y)
  saved_x=x;saved_y=y
  call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_inexact,mod(id,2)==0)
  do i=1,size(ieee_all)
   call ieee_get_flag(ieee_all(i),before(i));call ieee_get_halting_mode(ieee_all(i),halt(i))
  end do
  if(mode==1)then
   k=pairwise_kernels(x,metric=trim(metric),gamma=.4_dp,degree=2._dp,coef0=.3_dp,filter_params=.true.)
  else if(mode==2)then
   k=pairwise_kernels(x,x,metric=trim(metric),gamma=.4_dp,degree=2._dp,coef0=.3_dp,filter_params=.true.)
  else
   k=pairwise_kernels(x,y,metric=trim(metric),gamma=.4_dp,degree=2._dp,coef0=.3_dp,filter_params=.true.)
  end if
  do i=1,size(ieee_all)
   call ieee_get_flag(ieee_all(i),after(i));call ieee_get_halting_mode(ieee_all(i),halt_after(i))
  end do
  call require(all(before.eqv.after).and.all(halt.eqv.halt_after),'CSR kernel preserves IEEE state')
  call require(all(x%data==saved_x%data).and.all(y%data==saved_y%data),'CSR kernel preserves caller data')
  call require(all(x%indices==saved_x%indices).and.all(y%indices==saved_y%indices),'CSR kernel preserves indices')
  call require(all(x%indptr==saved_x%indptr).and.all(y%indptr==saved_y%indptr),'CSR kernel preserves pointers')
  write(*,*)size(k,1),size(k,2)
  write(*,'(*(es26.17e3,1x))')k
 end do
contains
 subroutine read_csr(a)
  type(csr_matrix),intent(out)::a
  read(*,*)a%n_rows,a%n_cols,nnz
  allocate(a%indptr(a%n_rows+1),a%indices(nnz),a%data(nnz))
  read(*,*)a%indptr
  read(*,*)a%indices
  read(*,*)a%data
 end subroutine
end program
