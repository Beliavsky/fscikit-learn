program reference_callable_svm_driver
 use sklearn_common,only:dp
 use sklearn_kernel_svm,only:svr,nu_svr,one_class_svm
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_libsvm_sparse,only:sparse_inner,svm_sorted
 implicit none
 type(svr)::r
 type(nu_svr)::nr
 type(one_class_svm)::one
 real(dp),allocatable::x(:,:),query(:,:),target(:),weights(:),prediction(:),decision(:),samples(:),dual(:)
 integer,allocatable::support(:),original(:)
 integer::u,v,cases,id,n,d,m,family,limit,storage,weighted,shrinking,kind,iterations,status
 real(dp)::bias,gamma,offset
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do id=1,cases
  read(u,*)n,d,m,family,limit,storage,weighted,shrinking,kind
  allocate(x(n,d),query(m,d),target(n),weights(n))
  read(u,*)x;read(u,*)target;read(u,*)weights;read(u,*)query
  select case(family)
  case(0)
   r=svr();r%kernel='callable';r%kernel_function=>dense_kernel;r%sparse_kernel_function=>sparse_kernel
   r%tol=1.e-6_dp;r%max_iter=limit;r%shrinking=shrinking==1
   r%c=1.3_dp
   if(storage==0)then
    if(weighted==1)then
     call r%fit(x,target,weights)
    else
     call r%fit(x,target)
    end if
    prediction=r%predict(query);decision=prediction;samples=prediction
   else
    if(weighted==1)then
     call r%fit(csr_from_dense(x),target,weights)
    else
     call r%fit(csr_from_dense(x),target)
    end if
    prediction=r%predict(csr_from_dense(query));decision=prediction;samples=prediction
   end if
   support=r%support_;original=r%support_original_;dual=r%dual_coef_
   bias=r%intercept_;gamma=r%gamma_;iterations=r%n_iter_;status=r%fit_status_;offset=-bias
  case(1)
   nr=nu_svr();nr%kernel='callable';nr%kernel_function=>dense_kernel;nr%sparse_kernel_function=>sparse_kernel
   nr%tol=1.e-6_dp;nr%max_iter=limit;nr%shrinking=shrinking==1
   nr%c=1.3_dp
   nr%nu=.2_dp
   if(storage==0)then
    if(weighted==1)then
     call nr%fit(x,target,weights)
    else
     call nr%fit(x,target)
    end if
    prediction=nr%predict(query);decision=prediction;samples=prediction
   else
    if(weighted==1)then
     call nr%fit(csr_from_dense(x),target,weights)
    else
     call nr%fit(csr_from_dense(x),target)
    end if
    prediction=nr%predict(csr_from_dense(query));decision=prediction;samples=prediction
   end if
   support=nr%support_;original=nr%support_original_;dual=nr%dual_coef_
   bias=nr%intercept_;gamma=nr%gamma_;iterations=nr%n_iter_;status=nr%fit_status_;offset=-bias
  case(2)
   one=one_class_svm();one%kernel='callable';one%kernel_function=>dense_kernel;one%sparse_kernel_function=>sparse_kernel
   one%tol=1.e-6_dp;one%max_iter=limit;one%shrinking=shrinking==1
   one%nu=.2_dp
   if(storage==0)then
    if(weighted==1)then
     call one%fit(x,weights)
    else
     call one%fit(x)
    end if
    prediction=real(one%predict(query),dp);decision=one%decision_function(query);samples=one%score_samples(query)
   else
    if(weighted==1)then
     call one%fit(csr_from_dense(x),weights)
    else
     call one%fit(csr_from_dense(x))
    end if
    prediction=real(one%predict(csr_from_dense(query)),dp);decision=one%decision_function(csr_from_dense(query));samples=one%score_samples(csr_from_dense(query))
   end if
   support=one%support_;original=one%support_original_;dual=one%dual_coef_
   bias=one%intercept_;gamma=one%gamma_;iterations=one%n_iter_;status=one%fit_status_;offset=-bias
  end select
  write(v,*)id,size(support),iterations,status,gamma,bias,offset
  write(v,*)support;write(v,*)original;write(v,*)dual
  write(v,*)prediction;write(v,*)decision;write(v,*)samples
  deallocate(x,query,target,weights,prediction,decision,samples,dual,support,original)
 end do
 close(u);close(v)
contains
 function dense_kernel(a,b) result(k)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::k(:,:)
  integer::i,j
  allocate(k(size(a,1),size(b,1)))
  do j=1,size(b,1)
   do i=1,size(a,1)
    if(kind==0)then
     k(i,j)=exp(-.4_dp*sum((a(i,:)-b(j,:))**2))
    else
     k(i,j)=(.2_dp*sum(a(i,:)*b(j,:))+.7_dp)**2
    end if
   end do
  end do
 end function
 function sparse_kernel(a,b) result(k)
  type(csr_matrix),intent(in)::a,b
  type(csr_matrix)::aa,bb
  real(dp),allocatable::k(:,:)
  integer::i,j
  aa=svm_sorted(a);bb=svm_sorted(b)
  allocate(k(a%n_rows,b%n_rows))
  do j=1,b%n_rows
   do i=1,a%n_rows
    if(kind==0)then
     k(i,j)=exp(-.4_dp*sparse_inner(aa,i,bb,j,.true.))
    else
     k(i,j)=(.2_dp*sparse_inner(aa,i,bb,j,.false.)+.7_dp)**2
    end if
   end do
  end do
 end function
end program
