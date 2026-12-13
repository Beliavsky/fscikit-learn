program reference_model_selector_svm_driver
 use sklearn,only:dp,select_from_model,linear_svc,linear_svr,svc,nu_svc,svr,nu_svr,csr_matrix,csr_from_dense,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_negative_inf
 implicit none
 type(select_from_model)::model
 type(linear_svc)::lc
 type(linear_svr)::lr
 type(svc)::sc
 type(nu_svc)::nc
 type(svr)::sr
 type(nu_svr)::nr
 class(*),allocatable::base
 type(csr_matrix)::stored,reduced
 real(dp),allocatable::x(:,:),y(:),w(:),z(:,:),weights(:)
 integer,allocatable::labels(:)
 integer::n,p,k,storage,prefit,rank,config,i,input,output
 logical::classifier
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,storage,prefit,rank,config
 allocate(x(n,p),y(n),w(n));do i=1,n;read(input,*)x(i,:),y(i),w(i);enddo;close(input)
 if(config/=0)weights=w
 labels=int(y);classifier=any(k==[1,3,4,7,8])
 lc%dual='false';lc%tol=1.e-10_dp;lc%max_iter=10000;lc%random_state=7
 if(k==7)lc%penalty='l1'
 lr%dual='false';lr%loss='squared_epsilon_insensitive';lr%epsilon=.1_dp;lr%tol=1.e-10_dp;lr%max_iter=10000;lr%random_state=7
 sc%kernel='linear';sc%tol=1.e-9_dp
 nc%kernel='linear';nc%tol=1.e-9_dp;nc%nu=.3_dp
 if(k==8)nc%max_iter=1000
 sr%kernel='linear';sr%tol=1.e-9_dp;sr%epsilon=.1_dp
 nr%kernel='linear';nr%tol=1.e-3_dp;nr%nu=.3_dp
 if(k==9)then
  nr%tol=1.e-9_dp;nr%max_iter=1000
 endif
 select case(k)
 case(1,7);allocate(base,source=lc)
 case(2);allocate(base,source=lr)
 case(3);allocate(base,source=sc)
 case(4,8);allocate(base,source=nc)
 case(5);allocate(base,source=sr)
 case(6,9);allocate(base,source=nr)
 end select
 stored=csr_from_dense(x)
 select type(base)
 type is(linear_svc)
  if(storage==0)then
   call base%fit(x,labels,weights)
  else
   call base%fit(stored,labels,weights)
  endif
 type is(linear_svr)
  if(storage==0)then
   call base%fit(x,y,weights)
  else
   call base%fit(stored,y,weights)
  endif
 type is(svc)
  if(storage==0)then
   call base%fit(x,labels,weights)
  else
   call base%fit(stored,labels,weights)
  endif
 type is(nu_svc)
  if(storage==0)then
   call base%fit(x,labels,weights)
  else
   call base%fit(stored,labels,weights)
  endif
 type is(svr)
  if(storage==0)then
   call base%fit(x,y,weights)
  else
   call base%fit(stored,y,weights)
  endif
 type is(nu_svr)
  if(storage==0)then
   call base%fit(x,y,weights)
  else
   call base%fit(stored,y,weights)
  endif
 end select
 if(config==1)then
  model%threshold='median';model%norm_order=-2;model%importance_getter='coef_'
 else if(config==2)then
  model%threshold='value';model%numeric_threshold=ieee_value(0._dp,ieee_negative_inf)
  model%norm_order=ieee_value(0._dp,ieee_positive_inf);model%max_features=2
 endif
 if(config==2.and.any(k==[3,4,5,6,8,9]))then
  model%importance_getter='callback';model%importance_func=>coef_array
 endif
 model%prefit=prefit==1
 if(prefit==1)then
  if(storage==0)then
   call model%fit(x(:1,:2),estimator=base)
  else if(storage==1)then
   call model%fit(csr_from_dense(x(:1,:2)),estimator=base)
  else
   call model%fit(csc_from_csr(csr_from_dense(x(:1,:2))),estimator=base)
  endif
 else
  if(storage==0)then
   if(rank==0)then
    call model%fit(x,y,base,sample_weight=weights)
   else
    call model%fit(x,reshape(y,[n,1]),base,sample_weight=weights)
   endif
  else if(storage==1)then
   if(rank==0)then
    call model%fit(stored,y,base,sample_weight=weights)
   else
    call model%fit(stored,reshape(y,[n,1]),base,sample_weight=weights)
   endif
  else
   if(rank==0)then
    call model%fit(csc_from_csr(stored),y,base,sample_weight=weights)
   else
    call model%fit(csc_from_csr(stored),reshape(y,[n,1]),base,sample_weight=weights)
   endif
  endif
 endif
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 select type(fitted=>model%estimator_)
 type is(nu_svc)
  call emit('fit_status',real([fitted%fit_status_],dp));call emit('iterations',real(fitted%n_iter_,dp))
 type is(nu_svr)
  call emit('fit_status',real([fitted%fit_status_],dp));call emit('iterations',real([fitted%n_iter_],dp))
 end select
 call emit('importance',model%feature_importances());call emit('threshold',[model%threshold_value()])
 call emit('support',real(merge(1,0,model%get_support()),dp));call emit('features',real([model%n_features_in_],dp))
 z=model%transform(x);call emit('dense',reshape(z,[size(z)]))
 reduced=model%transform(stored);z=reduced%to_dense();call emit('sparse',reshape(z,[size(z)]))
 z=model%inverse_transform(model%transform(x));call emit('inverse',reshape(z,[size(z)]))
 close(output)
 contains
 subroutine coef_array(estimator,values,matrix)
 class(*),intent(in)::estimator
 real(dp),allocatable,intent(out)::values(:,:)
 logical,intent(out)::matrix
 matrix=.false.
 select type(estimator)
 type is(svc)
  if(allocated(estimator%coef_))values=estimator%coef_
  if(allocated(estimator%coef_csr_))values=estimator%coef_csr_%to_dense()
  matrix=.true.
 type is(nu_svc)
  if(allocated(estimator%coef_))values=estimator%coef_
  if(allocated(estimator%coef_csr_))values=estimator%coef_csr_%to_dense()
  matrix=.true.
 type is(svr)
  if(allocated(estimator%coef_))values=reshape(estimator%coef_,[1,size(estimator%coef_)])
  if(allocated(estimator%coef_csr_))then
   values=estimator%coef_csr_%to_dense();matrix=.true.
  endif
 type is(nu_svr)
  if(allocated(estimator%coef_))values=reshape(estimator%coef_,[1,size(estimator%coef_)])
  if(allocated(estimator%coef_csr_))then
   values=estimator%coef_csr_%to_dense();matrix=.true.
  endif
 end select
 end subroutine
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
