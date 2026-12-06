program reference_svm_class_weight_driver
 use sklearn_common,only:dp,unique_labels
 use sklearn_class_weight,only:class_weight_map
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_libsvm_sparse,only:sparse_inner,svm_sorted
 implicit none
 type(svc)::c
 type(nu_svc)::nu
 real(dp),allocatable::x(:,:),query(:,:),target(:),weights(:),prediction(:),decision(:,:),prob(:,:),logprob(:,:),dual(:,:),bias(:),pa(:),pb(:),class_weights(:)
 integer,allocatable::labels(:),classes(:),support(:),iterations(:)
 integer::u,v,cases,id,n,d,m,family,limit,storage,weighted,shrinking,probability,k,shape,status,features,kind,j,cw_mode
 real(dp)::gamma,score_value
 logical::converged
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do id=1,cases
  read(u,*)n,d,m,family,limit,storage,weighted,shrinking,probability,k,shape,kind,cw_mode
  allocate(x(n,d),query(m,d),target(n),weights(n),labels(n))
  read(u,*)x;read(u,*)labels;read(u,*)target;read(u,*)weights;read(u,*)query
  classes=[integer::];prob=spread(spread(0._dp,1,m),2,max(1,k));logprob=prob
  select case(family)
  case(0)
   c=svc();c%c=1.3_dp;c%gamma=.4_dp;c%tol=1.e-6_dp;c%max_iter=limit
   c%shrinking=shrinking==1;c%probability=probability==1;c%random_state=17
   if(storage==2)c%kernel='precomputed'
   if(storage>=3)then
    c%kernel='callable';c%kernel_function=>dense_kernel;c%sparse_kernel_function=>sparse_kernel
   end if
   call configure_weight(c,cw_mode,labels)
   if(shape==1)c%decision_function_shape='ovo'
   if(storage==1.or.storage==4)then
    if(weighted==1)then
     call c%fit(csr_from_dense(x),labels,weights)
    else
     call c%fit(csr_from_dense(x),labels)
    end if
    prediction=real(c%predict(csr_from_dense(query)),dp);decision=c%decision_function(csr_from_dense(query))
    if(probability==1)then
     prob=c%predict_proba(csr_from_dense(query));logprob=c%predict_log_proba(csr_from_dense(query))
    end if
    score_value=c%score(csr_from_dense(query),labels(:m),[(real(j,dp),j=1,m)])
   else
    if(weighted==1)then
     call c%fit(x,labels,weights)
    else
     call c%fit(x,labels)
    end if
    prediction=real(c%predict(query),dp);decision=c%decision_function(query)
    if(probability==1)then
     prob=c%predict_proba(query);logprob=c%predict_log_proba(query)
    end if
    score_value=c%score(query,labels(:m),[(real(j,dp),j=1,m)])
   end if
   classes=c%classes_;support=c%support_;dual=c%dual_coef_;bias=c%intercept_;iterations=c%n_iter_per_pair_
   pa=c%probA_;pb=c%probB_;class_weights=c%class_weight_
   gamma=c%gamma_;features=c%n_features_in_;status=c%fit_status_;converged=c%converged_
  case(1)
   nu=nu_svc();nu%nu=.2_dp;nu%gamma=.4_dp;nu%tol=1.e-6_dp;nu%max_iter=limit
   nu%shrinking=shrinking==1;nu%probability=probability==1;nu%random_state=17
   if(storage==2)nu%kernel='precomputed'
   if(storage>=3)then
    nu%kernel='callable';nu%kernel_function=>dense_kernel;nu%sparse_kernel_function=>sparse_kernel
   end if
   call configure_weight(nu,cw_mode,labels)
   if(shape==1)nu%decision_function_shape='ovo'
   if(storage==1.or.storage==4)then
    if(weighted==1)then
     call nu%fit(csr_from_dense(x),labels,weights)
    else
     call nu%fit(csr_from_dense(x),labels)
    end if
    prediction=real(nu%predict(csr_from_dense(query)),dp);decision=nu%decision_function(csr_from_dense(query))
    if(probability==1)then
     prob=nu%predict_proba(csr_from_dense(query));logprob=nu%predict_log_proba(csr_from_dense(query))
    end if
    score_value=nu%score(csr_from_dense(query),labels(:m),[(real(j,dp),j=1,m)])
   else
    if(weighted==1)then
     call nu%fit(x,labels,weights)
    else
     call nu%fit(x,labels)
    end if
    prediction=real(nu%predict(query),dp);decision=nu%decision_function(query)
    if(probability==1)then
     prob=nu%predict_proba(query);logprob=nu%predict_log_proba(query)
    end if
    score_value=nu%score(query,labels(:m),[(real(j,dp),j=1,m)])
   end if
   classes=nu%classes_;support=nu%support_;dual=nu%dual_coef_;bias=nu%intercept_;iterations=nu%n_iter_
   pa=nu%probA_;pb=nu%probB_;class_weights=nu%class_weight_
   gamma=nu%gamma_;features=nu%n_features_in_;status=nu%fit_status_;converged=nu%converged_
  end select
  write(v,*)id,size(classes),size(support),size(dual,1),size(bias),size(iterations),size(decision,2)
  write(v,*)classes;write(v,*)support;write(v,*)dual;write(v,*)bias;write(v,*)iterations
  write(v,*)prediction;write(v,*)decision;write(v,*)prob;write(v,*)logprob;write(v,*)pa;write(v,*)pb
  write(v,*)class_weights
  write(v,*)gamma,features,status,merge(1,0,converged),score_value
  deallocate(x,query,target,weights,labels,prediction,decision,prob,logprob,pa,pb,class_weights,dual,bias,classes,support,iterations)
 end do
 close(u);close(v)
contains
 subroutine configure_weight(model,mode,y)
  class(*),intent(inout)::model
  integer,intent(in)::mode,y(:)
  type(class_weight_map)::mapping
  integer,allocatable::classes(:)
  integer::i
  classes=unique_labels(y)
  mapping%labels=classes;mapping%weights=[(1._dp+.3_dp*i,i=1,size(classes))]
  select case(mode)
  case(0,1)
   select type(model)
   type is(svc)
    if(mode==0)call model%set_class_weight('none')
    if(mode==1)call model%set_class_weight('balanced')
   type is(nu_svc)
    if(mode==0)call model%set_class_weight('none')
    if(mode==1)call model%set_class_weight('balanced')
   end select
   return
  case(3);mapping%labels=classes(:1);mapping%weights=[2.3_dp]
  case(4);mapping%labels=[classes,99];mapping%weights=[mapping%weights,17._dp]
  case(5);mapping%labels=[99];mapping%weights=[2._dp]
  case(6);mapping%weights=0
  case(7);mapping%weights=1;mapping%weights(1)=0
  case(8);mapping%weights=-1
  case(9);mapping%weights=1;mapping%weights(1)=-1
  case(10);mapping%weights=1;mapping%weights(1)=ieee_value(0._dp,ieee_quiet_nan)
  case(11);mapping%weights=1;mapping%weights(1)=ieee_value(0._dp,ieee_positive_inf)
  case(12);mapping%labels=[integer::];mapping%weights=[real(dp)::]
  case(13);mapping%labels=[classes(1),99];mapping%weights=[2._dp,3._dp]
  case(14);mapping%weights=ieee_value(0._dp,ieee_quiet_nan)
  case(15);mapping%weights=ieee_value(0._dp,ieee_positive_inf)
  case(16);mapping%weights=1;mapping%weights(1)=ieee_value(0._dp,ieee_quiet_nan);mapping%weights(2)=ieee_value(0._dp,ieee_positive_inf)
  end select
  select type(model)
  type is(svc);call model%set_class_weight(mapping)
  type is(nu_svc);call model%set_class_weight(mapping)
  end select
 end subroutine
 function dense_kernel(a,b) result(k)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::k(:,:)
  integer::i,j
  allocate(k(size(a,1),size(b,1)))
  do j=1,size(b,1)
   do i=1,size(a,1)
    if(kind==0.or.kind==2)then
     k(i,j)=exp(-.4_dp*sum((a(i,:)-b(j,:))**2))
     if(kind==2)k(i,j)=k(i,j)+.01_dp*(sum(a(i,:))-sum(b(j,:)))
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
    if(kind==0.or.kind==2)then
     k(i,j)=exp(-.4_dp*sparse_inner(aa,i,bb,j,.true.))
     if(kind==2)k(i,j)=k(i,j)+.01_dp*(sum(aa%data(aa%indptr(i):aa%indptr(i+1)-1))-sum(bb%data(bb%indptr(j):bb%indptr(j+1)-1)))
    else
     k(i,j)=(.2_dp*sparse_inner(aa,i,bb,j,.false.)+.7_dp)**2
    end if
   end do
  end do
 end function
end program
