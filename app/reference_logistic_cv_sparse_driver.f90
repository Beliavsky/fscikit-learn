program reference_logistic_cv_sparse_driver
  use sklearn_linear_model, only: logistic_regression_cv,logistic_regression
  use sklearn_common, only: dp,unique_labels
  use sklearn_class_weight,only:class_weight_map
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_common,only:require
  implicit none
  type(logistic_regression_cv) :: model
  type(logistic_regression) :: base
  type(class_weight_map)::mapping
  type(csr_matrix)::sparse_x,sparse_query
  integer,allocatable::saved_ptr(:),saved_indices(:)
  real(dp),allocatable::saved_data(:)
  character(16)::storage_arg,raw_arg
  integer::storage
  real(dp), allocatable :: x(:,:),query(:,:),weight(:),test_weight(:),prob(:,:),decision(:,:),base_weight(:)
  integer, allocatable :: y(:),truth(:),predicted(:)
  integer :: input,output,n,p,m,ncs,nfolds,weighted,classmode,intercept,refit,i,j,f,nt,nv
  character(16)::solver,weight_interface,multi_class
  character(512) :: file
  call get_command_argument(1,file); open(newunit=input,file=trim(file),status='old')
  call get_command_argument(2,file); open(newunit=output,file=trim(file),status='replace')
  call get_command_argument(3,solver);if(len_trim(solver)>0)model%solver=solver
  read(input,*) n,p,m,ncs,nfolds,weighted,classmode
  read(input,*) model%n_cs,model%cv,model%max_iter,model%tol,intercept,refit,model%scoring
  model%fit_intercept=intercept==1; model%refit=refit==1; model%class_weight_balanced=classmode==1
  if(ncs>0) then
    allocate(model%cs(ncs)); read(input,*) model%cs
  end if
  allocate(x(n,p),y(n),query(m,p),truth(m),test_weight(m))
  do i=1,n
    read(input,*) x(i,:)
  end do
  read(input,*) y
  if(weighted==1) then
    allocate(weight(n)); read(input,*) weight
  end if
  do i=1,m
    read(input,*) query(i,:)
  end do
  read(input,*) truth; read(input,*) test_weight
  if(classmode==2) then
    read(input,*) j
    allocate(model%class_weight(j)); read(input,*) model%class_weight
  end if
  if(nfolds>0) then
    allocate(model%splits(nfolds))
    do f=1,nfolds
      read(input,*) nt,nv; allocate(model%splits(f)%train(nt),model%splits(f)%test(nv))
      read(input,*) model%splits(f)%train; read(input,*) model%splits(f)%test
    end do
  end if
  call get_command_argument(4,weight_interface);call get_command_argument(5,multi_class)
  if(len_trim(multi_class)>0)model%multi_class=multi_class
  if(weight_interface=='typed')then
    if(classmode==1)then
      call model%set_class_weight('balanced')
    else if(classmode==2)then
      mapping%labels=unique_labels(y);mapping%weights=model%class_weight
      call model%set_class_weight(mapping)
    else
      call model%set_class_weight('none')
    end if
  end if
  call get_command_argument(6,storage_arg);read(storage_arg,*)storage
  call get_command_argument(7,raw_arg)
  sparse_x=csr_from_dense(x);sparse_query=csr_from_dense(query)
  if(raw_arg=='raw')then
    sparse_x=raw_matrix(x);sparse_query=raw_matrix(query)
  end if
  saved_ptr=sparse_x%indptr;saved_indices=sparse_x%indices;saved_data=sparse_x%data
  if(mod(storage,2)==1)then
    call model%fit(sparse_x,y,weight)
  else
    call model%fit(x,y,weight)
  end if
  call require(all(sparse_x%indptr==saved_ptr).and.all(sparse_x%indices==saved_indices).and.all(sparse_x%data==saved_data), &
    'CV fitting preserves original CSR storage')
  call emit('classes',real(model%classes_,dp)); call emit('path_classes',real(model%path_classes_,dp))
  call emit('grid',model%cs_); call emit('selected',model%c_); call emit('cw',model%class_weight_)
  call emit('scores',reshape(model%scores_,[size(model%scores_)]))
  call emit('paths',reshape(model%coefs_paths_,[size(model%coefs_paths_)]))
  call emit('init',reshape(model%refit_init_,[size(model%refit_init_)]))
  call emit('coef',reshape(model%coef_,[size(model%coef_)])); call emit('bias',model%intercept_)
  if(storage>=2)then
    prob=model%predict_proba(sparse_query);decision=model%decision_function(sparse_query);predicted=model%predict(sparse_query)
  else
    prob=model%predict_proba(query);decision=model%decision_function(query);predicted=model%predict(query)
  end if
  call emit('proba',reshape(prob,[size(prob)])); call emit('decision',reshape(decision,[size(decision)]))
  call emit('predict',real(predicted,dp))
  if(model%scoring/='roc_auc'.or.size(model%classes_)==2)then
    if(storage>=2)then
      call emit('score',[model%score(sparse_query,truth)])
      call emit('weighted_score',[model%score(sparse_query,truth,test_weight)])
    else
      call emit('score',[model%score(query,truth)])
      call emit('weighted_score',[model%score(query,truth,test_weight)])
    end if
  end if
  call emit('best',real(model%best_c_indices_,dp)); call emit('features',[real(model%n_features_in_,dp)])
  call emit('native_iterations',real(reshape(model%n_iter_path_,[size(model%n_iter_path_)]),dp))
  call emit('native_converged',real(reshape(merge(1,0,model%converged_path_),[size(model%converged_path_)]),dp))
  call emit('class_scores',reshape(model%score_paths_,[size(model%score_paths_)]))
  call emit('class_iterations',real(reshape(model%n_iter_paths_,[size(model%n_iter_paths_)]),dp))
  call emit('class_best',real(reshape(model%best_c_indices_by_class_,[size(model%best_c_indices_by_class_)]),dp))

  ! Base LogisticRegression now accepts the source optional score weights.
  base%classes_=model%classes_; base%coef_=model%coef_; base%intercept_=model%intercept_
  call emit('base_weighted_accuracy',[base%score(query,truth,test_weight)])
  base_weight=test_weight; base_weight(1)=-.5_dp
  call emit('base_signed_accuracy',[base%score(query,truth,base_weight)])
  do f=1,size(model%cv_splits_)
    write(output,'(a,i0,*(1x,i0))') 'train',f,model%cv_splits_(f)%train
    write(output,'(a,i0,*(1x,i0))') 'test',f,model%cv_splits_(f)%test
  end do
  ! Genuine refit with a new width, class set and configuration.
  if(allocated(model%cs)) deallocate(model%cs)
  if(allocated(model%splits)) deallocate(model%splits)
  if(allocated(model%class_weight)) deallocate(model%class_weight)
  call model%set_class_weight('none');model%multi_class='auto'
  model%cv=2; model%n_cs=2; model%scoring='accuracy'; model%class_weight_balanced=.false.; model%refit=.true.
  call model%fit(reshape([-2._dp,-1._dp,-.5_dp,.5_dp,1._dp,2._dp],[6,1]),[9,9,4,9,4,4])
  call emit('refit_classes',real(model%classes_,dp)); call emit('refit_features',[real(model%n_features_in_,dp)])
  call emit('refit_grid',model%cs_)
contains
  function raw_matrix(a)result(z)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::z
    integer::r,c,used
    z%n_rows=size(a,1);z%n_cols=size(a,2);used=0
    do r=1,z%n_rows
      do c=z%n_cols,1,-1
        if(a(r,c)/=0)then
          used=used+2
        else if(mod(r+c,3)==0)then
          used=used+1
        end if
      end do
    end do
    allocate(z%indptr(z%n_rows+1),z%indices(used),z%data(used));used=0;z%indptr(1)=1
    do r=1,z%n_rows
      do c=z%n_cols,1,-1
        if(a(r,c)/=0)then
          z%indices(used+1:used+2)=c;z%data(used+1:used+2)=[1.25_dp*a(r,c),-.25_dp*a(r,c)];used=used+2
        else if(mod(r+c,3)==0)then
          used=used+1;z%indices(used)=c;z%data(used)=0
        end if
      end do
      z%indptr(r+1)=used+1
    end do
  end function
  subroutine emit(name,values)
    character(*), intent(in) :: name
    real(dp), intent(in) :: values(:)
    write(output,'(a,*(1x,es25.16e3))') name,values
  end subroutine
end program
