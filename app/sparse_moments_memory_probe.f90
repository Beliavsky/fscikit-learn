program sparse_moments_memory_probe
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::rows=100000,cols=100000000
  integer::i
  integer,allocatable::ptr(:),indices(:)
  real(dp),allocatable::data(:),m(:),v(:),n(:),lm(:),lv(:),ln(:)
  real(dp)::want_mean,want_var
  type(csr_matrix)::x
  allocate(ptr(rows+1),indices(2*rows),data(2*rows))
  do i=1,rows
    ptr(i)=2*i-1;indices(2*i-1:2*i)=[1,cols];data(2*i-1:2*i)=[2._dp,4._dp]
  end do
  ptr(rows+1)=2*rows+1;x=csr_from_arrays(rows,cols,ptr,indices,data)
  call mean_variance_axis(x,1,m,v,sum_weights=n)
  want_mean=6._dp/cols;want_var=20._dp/cols-want_mean**2
  call require(all(abs(m-want_mean)<1.e-22_dp).and.all(abs(v-want_var)<1.e-21_dp),'large row identities')
  call require(all(n==cols),'large implicit counts')
  lm=m;lv=v;ln=n;call incr_mean_variance_axis(x,1,lm,lv,ln,m,v,n)
  call require(all(abs(m-want_mean)<1.e-22_dp).and.all(abs(v-want_var)<1.e-21_dp),'large online row identities')
  call require(all(n==2._dp*cols).and.all(x%data==data).and.all(x%indices==indices),'large state and immutable CSR')
  print *,'large sparse moments: PASS',rows,cols,2*rows
end program
