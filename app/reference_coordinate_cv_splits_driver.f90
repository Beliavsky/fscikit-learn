program reference_coordinate_cv_splits_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:elastic_net_cv,lasso_cv
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 implicit none
 class(elastic_net_cv),allocatable::model
 type(csr_matrix)::rows
 type(csc_matrix)::columns
 real(dp),allocatable::dense(:,:),target(:,:),weights(:),alphas(:),ratios(:),prediction(:)
 real(dp)::tol,eps,scalar
 integer::u,v,kind,storage,rank,positive,intercept,selection,weightmode,grid,cv,maxiter,seed,precompute,n,t,p,k,ns,f,nfolds
 integer,allocatable::before(:),after(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,storage,rank,positive,intercept,selection,weightmode,grid,cv,maxiter,seed,precompute,tol,eps,scalar
 read(u,*)k;allocate(ratios(k));read(u,*)ratios
 read(u,*)k;allocate(alphas(k));read(u,*)alphas
 read(u,*)n,t;allocate(target(n,t));read(u,*)target
 read(u,*)k;allocate(weights(k));read(u,*)weights
 read(u,*)columns%n_rows,columns%n_cols,n,p;allocate(columns%indptr(p),columns%indices(n),columns%data(n))
 read(u,*)columns%indptr;read(u,*)columns%indices;read(u,*)columns%data
 rows%n_rows=columns%n_rows;rows%n_cols=columns%n_cols;rows%indptr=columns%indptr;rows%indices=columns%indices;rows%data=columns%data
 if(storage==0)dense=columns%to_dense()
 if(kind==0)then;allocate(elastic_net_cv::model)
 else;allocate(lasso_cv::model);end if
 model%tol=tol;model%max_iter=maxiter;model%positive=positive/=0;model%cv=cv;model%n_alphas=5;model%eps=eps;model%l1_ratios=ratios
 model%fit_intercept=intercept/=0;model%selection='cyclic';if(selection/=0)model%selection='random'
 model%precompute='auto';if(precompute==1)model%precompute='false';if(precompute==2)model%precompute='true'
 model%random_state=seed;if(grid==0)model%alphas=alphas
 read(u,*)nfolds
 allocate(model%splits(nfolds))
 do f=1,nfolds
  read(u,*)k;allocate(model%splits(f)%train(k));read(u,*)model%splits(f)%train
  read(u,*)k;allocate(model%splits(f)%test(k));read(u,*)model%splits(f)%test
 end do
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 call fit()
 call emit('coefficients',model%coef_);call emit('intercept',[model%intercept_]);call emit('dual_gap',[model%dual_gap_])
 call emit('iterations',[real(model%n_iter_,dp)]);call emit('choice',[model%alpha_,model%l1_ratio_,model%best_mse_])
 call emit('alphas',reshape(model%alphas_,[size(model%alphas_)]));call emit('mse',reshape(model%mse_path_,[size(model%mse_path_)]))
 if(storage==0)then;prediction=model%predict(dense)
 else if(storage==1)then;prediction=model%predict(rows)
 else;prediction=model%predict(columns);end if
 do f=1,size(model%splits)
  block
   character(20)::label
   write(label,'(i0)')f
   call emit('train'//trim(label),real(model%splits(f)%train,dp))
   call emit('test'//trim(label),real(model%splits(f)%test,dp))
  end block
 end do
 call emit('prediction',prediction);call emit('metadata',real([model%n_features_in_,model%n_targets_,merge(1,0,model%matrix_target_)],dp))
 call emit_csc('input',columns);call emit('target',reshape(target,[size(target)]));call emit('weights',weights)
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 subroutine fit()
  if(storage==0)then
   if(rank==0)then
    if(weightmode==0)then;call model%fit(dense,target(:,1))
    else if(weightmode==1)then;call model%fit(dense,target(:,1),weights)
    else;call model%fit(dense,target(:,1),scalar);end if
   else
    if(weightmode==0)then;call model%fit(dense,target)
    else if(weightmode==1)then;call model%fit(dense,target,weights)
    else;call model%fit(dense,target,scalar);end if
   end if
  else if(storage==1)then
   if(rank==0)then
    if(weightmode==0)then;call model%fit(rows,target(:,1))
    else if(weightmode==1)then;call model%fit(rows,target(:,1),weights)
    else;call model%fit(rows,target(:,1),scalar);end if
   else
    if(weightmode==0)then;call model%fit(rows,target)
    else if(weightmode==1)then;call model%fit(rows,target,weights)
    else;call model%fit(rows,target,scalar);end if
   end if
  else
   if(rank==0)then
    if(weightmode==0)then;call model%fit(columns,target(:,1))
    else if(weightmode==1)then;call model%fit(columns,target(:,1),weights)
    else;call model%fit(columns,target(:,1),scalar);end if
   else
    if(weightmode==0)then;call model%fit(columns,target)
    else if(weightmode==1)then;call model%fit(columns,target,weights)
    else;call model%fit(columns,target,scalar);end if
   end if
  end if
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
end program
