program reference_kernel_state_driver
 use sklearn_common,only:dp,require
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type result
  real(dp),allocatable::values(:),vectors(:,:),fit(:,:),train(:,:),query(:,:),dual(:,:),inverse(:,:)
 end type
 type(result)::results(2)
 type(kernel_pca)::model
 type(legacy_random_state)::rng
 type(csr_matrix)::sparse,query_sparse
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 real(dp)::normal(8),discard
 integer(int64)::seed,raw(8)
 integer::n,p,k,prefix,entry,solver,storage,kernel,remove,power,inverse,ios,number,i,r
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
 character(16),parameter::solvers(4)=[character(16)::'dense','arpack','randomized','auto']
 character(16),parameter::kernels(3)=[character(16)::'linear','rbf','precomputed']
 number=0
 do
  read(*,*,iostat=ios)n,p,k,seed,prefix,entry,solver,storage,kernel,remove,power,inverse
  if(ios<0)exit
  call require(ios==0,'invalid KernelPCA state request')
  allocate(x(n,p),q(3,p));read(*,*)x;read(*,*)q
  call seed_legacy_uint32(rng,seed)
  do i=1,prefix
   discard=rng%normal()
  end do
  model=kernel_pca();model%n_components=k;model%eigen_solver=solvers(solver+1)
  model%kernel=kernels(kernel+1);model%gamma=.4_dp;model%random_state=173
  model%remove_zero_eig=remove==1;model%iterated_power=power;model%fit_inverse_transform=inverse==1
  if(storage==1)then
   sparse=csr_from_dense(x);query_sparse=csr_from_dense(q)
  end if
  do r=1,2
   call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
   if(storage==0)then
    if(entry==0)then
     call model%fit(x,random_state=rng)
    else
     z=model%fit_transform(x,random_state=rng)
    end if
   else
    if(entry==0)then
     call model%fit(sparse,random_state=rng)
    else
     z=model%fit_transform(sparse,random_state=rng)
    end if
   end if
   call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
   call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'KernelPCA state changed IEEE status')
   call require(model%random_state==173,'KernelPCA state changed constructor seed')
   results(r)%values=model%eigenvalues_;results(r)%vectors=model%eigenvectors_
   if(entry==0)z=model%eigenvectors_*spread(sqrt(model%eigenvalues_),1,n)
   results(r)%fit=z
   if(storage==0)then
    results(r)%train=model%transform(x);results(r)%query=model%transform(q)
   else
    results(r)%train=model%transform(sparse);results(r)%query=model%transform(query_sparse)
   end if
   if(inverse==1)then
    results(r)%dual=model%dual_coef_;results(r)%inverse=model%inverse_transform(results(r)%query)
   else
    if(allocated(results(r)%dual))deallocate(results(r)%dual)
    if(allocated(results(r)%inverse))deallocate(results(r)%inverse)
   end if
  end do
  do i=1,8
   normal(i)=rng%normal()
  end do
  do i=1,8
   raw(i)=rng%raw_uint32()
  end do
  number=number+1;print '(a,i0)','CASE ',number
  do r=1,2
   print *,size(results(r)%values)
   print *,results(r)%values;print *,results(r)%vectors;print *,results(r)%fit
   print *,results(r)%train;print *,results(r)%query
   if(allocated(results(r)%dual))then
    print *,results(r)%dual;print *,results(r)%inverse
   else
    print *;print *
   end if
  end do
  print *,normal;print *,raw
  deallocate(x,q)
 end do
end program
