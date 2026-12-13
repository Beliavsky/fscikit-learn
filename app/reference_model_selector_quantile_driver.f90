program reference_model_selector_quantile_driver
 use sklearn,only:dp,select_from_model,quantile_regressor,logistic_regression,ridge_classifier,linear_discriminant_analysis, &
 multi_task_elastic_net,multi_task_lasso,csr_matrix,csr_from_dense,csc_from_csr
 implicit none
 type(select_from_model)::model
 type(quantile_regressor)::quantile
 type(logistic_regression)::logistic
 type(ridge_classifier)::ridge
 type(linear_discriminant_analysis)::lda
 type(multi_task_elastic_net)::elastic
 type(multi_task_lasso)::lasso
 type(csr_matrix)::stored,reduced
 class(*),allocatable::base
 real(dp),allocatable::x(:,:),y(:,:),w(:),weights(:),z(:,:)
 integer,allocatable::labels(:)
 integer::n,p,k,storage,prefit,rank,weighted,config,i,input,output
 real(dp)::level,alpha
 character(512)::arg
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,k,storage,prefit,rank,weighted,config,level,alpha
 allocate(x(n,p),y(n,2),w(n));do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo;close(input)
 if(weighted==1)weights=w
 labels=int(y(:,1))
 quantile%alpha=alpha;quantile%quantile=level
 logistic%solver='lbfgs';logistic%tol=1.e-10_dp;logistic%max_iter=10000
 ridge%alpha=.7_dp;ridge%solver='cholesky'
 lda%solver='lsqr';lda%shrinkage=.2_dp
 elastic%alpha=.03_dp;elastic%l1_ratio=.7_dp;elastic%tol=1.e-11_dp;elastic%max_iter=10000
 lasso%alpha=.03_dp;lasso%tol=1.e-11_dp;lasso%max_iter=10000
 stored=csr_from_dense(x)
 select case(k)
 case(1)
  if(storage==0)then
   call quantile%fit(x,y(:,1),weights)
  else
   call quantile%fit(stored,y(:,1),weights)
  endif
  allocate(base,source=quantile)
 case(2);call logistic%fit(x,labels);allocate(base,source=logistic)
 case(3);call ridge%fit(x,labels);allocate(base,source=ridge)
 case(4);call lda%fit(x,labels);allocate(base,source=lda)
 case(5);call elastic%fit(x,y);allocate(base,source=elastic)
 case(6);call lasso%fit(x,y);allocate(base,source=lasso)
 end select
 if(config==1)then
  model%threshold='median';model%max_features=2;model%importance_getter='coef_';model%norm_order=-2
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
    call model%fit(x,y(:,1),base,sample_weight=weights)
   else
    call model%fit(x,y(:,:1),base,sample_weight=weights)
   endif
  else if(storage==1)then
   if(rank==0)then
    call model%fit(stored,y(:,1),base,sample_weight=weights)
   else
    call model%fit(stored,y(:,:1),base,sample_weight=weights)
   endif
  else
   if(rank==0)then
    call model%fit(csc_from_csr(stored),y(:,1),base,sample_weight=weights)
   else
    call model%fit(csc_from_csr(stored),y(:,:1),base,sample_weight=weights)
   endif
  endif
 endif
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 call emit('importance',model%feature_importances());call emit('threshold',[model%threshold_value()])
 call emit('support',real(merge(1,0,model%get_support()),dp));call emit('features',real([model%n_features_in_],dp))
 z=model%transform(x);call emit('dense',reshape(z,[size(z)]))
 reduced=model%transform(stored);z=reduced%to_dense();call emit('sparse',reshape(z,[size(z)]))
 z=model%inverse_transform(model%transform(x));call emit('inverse',reshape(z,[size(z)]))
 close(output)
 contains
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
