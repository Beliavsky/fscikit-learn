program reference_svm_iteration_driver
 use sklearn_common,only:dp
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(svc)::c
 type(nu_svc)::nu
 type(svr)::r
 type(nu_svr)::nr
 type(one_class_svm)::one
 real(dp),allocatable::x(:,:),query(:,:),target(:),weights(:),prediction(:),decision(:,:),prob(:,:),dual(:,:),bias(:)
 integer,allocatable::labels(:),classes(:),support(:),iterations(:)
 integer::u,v,cases,id,n,d,m,family,limit,storage,weighted,shrinking,probability,k,shape,status,features
 real(dp)::gamma
 logical::converged
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do id=1,cases
  read(u,*)n,d,m,family,limit,storage,weighted,shrinking,probability,k,shape
  allocate(x(n,d),query(m,d),target(n),weights(n),labels(n))
  read(u,*)x;read(u,*)labels;read(u,*)target;read(u,*)weights;read(u,*)query
  classes=[integer::];prob=spread(spread(0._dp,1,m),2,max(1,k))
  select case(family)
  case(0)
   c=svc();c%c=1.3_dp;c%gamma=.4_dp;c%tol=1.e-6_dp;c%max_iter=limit
   c%shrinking=shrinking==1;c%probability=probability==1;c%random_state=17
   if(storage==2)c%kernel='precomputed'
   if(shape==1)c%decision_function_shape='ovo'
   if(storage==1)then
    if(weighted==1)then
     call c%fit(csr_from_dense(x),labels,weights)
    else
     call c%fit(csr_from_dense(x),labels)
    end if
    prediction=real(c%predict(csr_from_dense(query)),dp);decision=c%decision_function(csr_from_dense(query))
    if(probability==1)prob=c%predict_proba(csr_from_dense(query))
   else
    if(weighted==1)then
     call c%fit(x,labels,weights)
    else
     call c%fit(x,labels)
    end if
    prediction=real(c%predict(query),dp);decision=c%decision_function(query)
    if(probability==1)prob=c%predict_proba(query)
   end if
   classes=c%classes_;support=c%support_;dual=c%dual_coef_;bias=c%intercept_;iterations=c%n_iter_per_pair_
   gamma=c%gamma_;features=c%n_features_in_;status=c%fit_status_;converged=c%converged_
  case(1)
   nu=nu_svc();nu%nu=.2_dp;nu%gamma=.4_dp;nu%tol=1.e-6_dp;nu%max_iter=limit
   nu%shrinking=shrinking==1;nu%probability=probability==1;nu%random_state=17
   if(storage==2)nu%kernel='precomputed'
   if(shape==1)nu%decision_function_shape='ovo'
   if(storage==1)then
    if(weighted==1)then
     call nu%fit(csr_from_dense(x),labels,weights)
    else
     call nu%fit(csr_from_dense(x),labels)
    end if
    prediction=real(nu%predict(csr_from_dense(query)),dp);decision=nu%decision_function(csr_from_dense(query))
    if(probability==1)prob=nu%predict_proba(csr_from_dense(query))
   else
    if(weighted==1)then
     call nu%fit(x,labels,weights)
    else
     call nu%fit(x,labels)
    end if
    prediction=real(nu%predict(query),dp);decision=nu%decision_function(query)
    if(probability==1)prob=nu%predict_proba(query)
   end if
   classes=nu%classes_;support=nu%support_;dual=nu%dual_coef_;bias=nu%intercept_;iterations=nu%n_iter_
   gamma=nu%gamma_;features=nu%n_features_in_;status=nu%fit_status_;converged=nu%converged_
  case(2)
   r=svr();r%c=1.3_dp;r%gamma=.4_dp;r%tol=1.e-6_dp;r%max_iter=limit;r%shrinking=shrinking==1
   if(storage==2)r%kernel='precomputed'
   if(storage==1)then
    if(weighted==1)then
     call r%fit(csr_from_dense(x),target,weights)
    else
     call r%fit(csr_from_dense(x),target)
    end if
    prediction=r%predict(csr_from_dense(query))
   else
    if(weighted==1)then
     call r%fit(x,target,weights)
    else
     call r%fit(x,target)
    end if
    prediction=r%predict(query)
   end if
   decision=reshape(prediction,[m,1]);support=r%support_;dual=reshape(r%dual_coef_,[1,size(support)])
   bias=[r%intercept_];iterations=[r%n_iter_];gamma=r%gamma_;features=r%n_features_in_;status=r%fit_status_;converged=r%converged_
  case(3)
   nr=nu_svr();nr%c=1.3_dp;nr%nu=.2_dp;nr%gamma=.4_dp;nr%tol=1.e-6_dp;nr%max_iter=limit;nr%shrinking=shrinking==1
   if(storage==2)nr%kernel='precomputed'
   if(storage==1)then
    if(weighted==1)then
     call nr%fit(csr_from_dense(x),target,weights)
    else
     call nr%fit(csr_from_dense(x),target)
    end if
    prediction=nr%predict(csr_from_dense(query))
   else
    if(weighted==1)then
     call nr%fit(x,target,weights)
    else
     call nr%fit(x,target)
    end if
    prediction=nr%predict(query)
   end if
   decision=reshape(prediction,[m,1]);support=nr%support_;dual=reshape(nr%dual_coef_,[1,size(support)])
   bias=[nr%intercept_];iterations=[nr%n_iter_];gamma=nr%gamma_;features=nr%n_features_in_;status=nr%fit_status_;converged=nr%converged_
  case(4)
   one=one_class_svm();one%nu=.2_dp;one%gamma=.4_dp;one%tol=1.e-6_dp;one%max_iter=limit;one%shrinking=shrinking==1
   if(storage==2)one%kernel='precomputed'
   if(storage==1)then
    if(weighted==1)then
     call one%fit(csr_from_dense(x),weights)
    else
     call one%fit(csr_from_dense(x))
    end if
    prediction=real(one%predict(csr_from_dense(query)),dp);decision=reshape(one%decision_function(csr_from_dense(query)),[m,1])
   else
    if(weighted==1)then
     call one%fit(x,weights)
    else
     call one%fit(x)
    end if
    prediction=real(one%predict(query),dp);decision=reshape(one%decision_function(query),[m,1])
   end if
   support=one%support_;dual=reshape(one%dual_coef_,[1,size(support)]);bias=[one%intercept_];iterations=[one%n_iter_]
   gamma=one%gamma_;features=one%n_features_in_;status=one%fit_status_;converged=one%converged_
  end select
  write(v,*)id,size(classes),size(support),size(dual,1),size(bias),size(iterations),size(decision,2)
  write(v,*)classes;write(v,*)support;write(v,*)dual;write(v,*)bias;write(v,*)iterations
  write(v,*)prediction;write(v,*)decision;write(v,*)prob
  write(v,*)gamma,features,status,merge(1,0,converged)
  deallocate(x,query,target,weights,labels,prediction,decision,prob,dual,bias,classes,support,iterations)
 end do
 close(u);close(v)
end program
