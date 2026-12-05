program reference_coordinate_estimators_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:elastic_net,lasso
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 implicit none
 class(elastic_net),allocatable::model
 type(csr_matrix)::rows
 type(csc_matrix)::columns
 real(dp),allocatable::dense(:,:),target(:,:),weights(:),prediction(:,:)
 real(dp)::alpha,ratio,tol,scalar
 integer::u,v,kind,storage,rank,positive,intercept,selection,weightmode,warm,maxiter,seed,n,t,p,k,ns
 integer,allocatable::before(:),after(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,storage,rank,positive,intercept,selection,weightmode,warm,maxiter,seed,alpha,ratio,tol,scalar
 read(u,*)n,t;allocate(target(n,t));read(u,*)target
 read(u,*)k;allocate(weights(k));read(u,*)weights
 read(u,*)columns%n_rows,columns%n_cols,n,p;allocate(columns%indptr(p),columns%indices(n),columns%data(n))
 read(u,*)columns%indptr;read(u,*)columns%indices;read(u,*)columns%data
 rows%n_rows=columns%n_rows;rows%n_cols=columns%n_cols;rows%indptr=columns%indptr;rows%indices=columns%indices;rows%data=columns%data
 if(storage==0)dense=columns%to_dense()
 if(kind==0)then;allocate(elastic_net::model)
 else;allocate(lasso::model);end if
 model%alpha=alpha;model%l1_ratio=ratio;model%tol=tol;model%max_iter=maxiter;model%positive=positive/=0
 model%fit_intercept=intercept/=0;model%selection='cyclic';if(selection/=0)model%selection='random'
 model%random_state=seed;model%warm_start=warm/=0
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(warm/=0)then
  model%alpha=alpha*2;model%max_iter=2;call fit();model%alpha=alpha;model%max_iter=maxiter
 end if
 call fit()
 call emit('coefficients',reshape(transpose(model%coef_matrix_),[size(model%coef_matrix_)]))
 call emit('intercept',model%intercepts_);call emit('dual_gaps',model%dual_gaps_);call emit('iterations',real(model%n_iter_per_target_,dp))
 if(storage==0)then;prediction=model%predict_matrix(dense)
 else if(storage==1)then;prediction=model%predict_matrix(rows)
 else;prediction=model%predict_matrix(columns);end if
 call emit('prediction',reshape(transpose(prediction),[size(prediction)]))
 call emit('metadata',real([model%n_features_in_,model%n_targets_,merge(1,0,model%matrix_target_)],dp))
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
