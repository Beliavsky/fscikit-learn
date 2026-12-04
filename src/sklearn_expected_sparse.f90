! sklearn 1.6.1 expected mutual information from sparse contingency margins.
! Compact occupied-column adapters and integral CSR validation are original MIT.
module sklearn_expected_sparse
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_cluster_metrics_core,only:integer_codes
 use sklearn_expected_information,only:expected_information_counts
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::expected_csr
contains
 real(dp)function expected_csr(contingency,n_samples)result(value)
  type(csr_matrix),intent(in)::contingency
  integer,intent(in)::n_samples
  integer(int64),allocatable::rows(:),columns(:),a(:),b(:),weights(:)
  integer,allocatable::indices(:),codes(:)
  integer(int64)::total,entry,row_total
  real(dp)::x
  integer::i,k,p,occupied_rows,occupied_columns
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call contingency%validate()
  call require(n_samples>=0,'expected MI n_samples must be nonnegative')
  call require(contingency%n_rows>0.and.contingency%n_cols>0,'expected MI contingency must be nonempty')
  allocate(rows(contingency%n_rows));rows=0;total=0;p=0
  do i=1,contingency%n_rows
   row_total=0
   do k=contingency%indptr(i),contingency%indptr(i+1)-1
    x=contingency%data(k)
    call require(ieee_is_finite(x),'expected MI CSR counts must be finite')
    call require(x>=0,'expected MI counts must be nonnegative')
    call require(x==aint(x),'expected MI CSR counts must be integral')
    call require(x<=real(int(n_samples,int64)-total,dp),'expected MI count sum mismatch')
    entry=int(x,int64);total=total+entry;row_total=row_total+entry
    if(entry>0)p=p+1
   end do
   rows(i)=row_total
  end do
  call require(total==int(n_samples,int64),'expected MI count sum mismatch')
  value=0
  if(n_samples>0.and.contingency%n_rows/=1.and.contingency%n_cols/=1)then
   allocate(indices(p),weights(p));p=0
   do k=1,contingency%nnz()
    if(contingency%data(k)<=0)cycle
    p=p+1;indices(p)=contingency%indices(k);weights(p)=int(contingency%data(k),int64)
   end do
   codes=integer_codes(int(indices,int64));occupied_columns=maxval(codes)
   allocate(columns(occupied_columns));columns=0
   do k=1,p
    columns(codes(k))=columns(codes(k))+weights(k)
   end do
   a=pack(rows,rows>0);b=columns
   occupied_rows=size(a)
   ! Preserve Source's one-axis shortcut using original extents, even after
   ! unused margins are compacted. Zero margins otherwise add no summands.
   if(occupied_rows==1)a=[a,0_int64]
   if(occupied_columns==1)b=[b,0_int64]
   value=expected_information_counts(a,b,n_samples)
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
