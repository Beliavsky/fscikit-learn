program reference_isolation_csr_driver
  use sklearn_isolation_forest, only: isolation_forest
  use sklearn_common, only: dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(isolation_forest) :: model
  real(dp), allocatable :: x(:,:),query(:,:),w(:),values(:),z(:,:),data(:)
  type(csr_matrix)::sparse_query
  integer,allocatable::pointer(:),columns(:)
  integer::nz,flip_missing
  integer :: n,p,nq,boot,warm,input,output,i,k,j,old,saved_features
  real(dp)::saved_fraction
  logical::extended
  character(512) :: path
  character(32) :: prefix,key
  call get_command_argument(3,key);extended=trim(key)=='--nodes'
  call get_command_argument(1,path); open(newunit=input,file=trim(path),status='old')
  read(input,*) n,p,nq,boot,warm,nz,flip_missing
  read(input,*) model%n_estimators,model%max_samples,model%max_features,model%random_state
  read(input,*) model%max_samples_fraction,model%max_features_fraction,model%contamination
  allocate(x(n,p),w(n),query(nq,p))
  do i=1,n
    read(input,*) x(i,:),w(i)
  end do
  do i=1,nq
    read(input,*) query(i,:)
  end do
  allocate(pointer(nq+1),columns(nz),data(nz))
  read(input,*)pointer;read(input,*)columns;read(input,*)data
  sparse_query=csr_from_arrays(nq,p,pointer,columns,data)
  close(input); model%bootstrap=boot==1
  if(warm>0) then
    old=model%n_estimators;saved_features=model%max_features;saved_fraction=model%max_features_fraction
    model%n_estimators=3
    if(warm==4)model%n_estimators=old
    if(warm==2)then
      model%max_features=1;model%max_features_fraction=0
    else if(warm==3)then
      model%max_features=p;model%max_features_fraction=0
    end if
    call model%fit(x,w)
    model%max_features=saved_features;model%max_features_fraction=saved_fraction
    model%warm_start=.true.;model%n_estimators=old
  end if
  call model%fit(x,w)
  if(flip_missing==1)then
    do k=1,model%n_estimators_
      do i=1,model%estimators_(k)%node_count_
        if(model%estimators_(k)%nodes_(i)%left/=0)model%estimators_(k)%nodes_(i)%missing_go_left=.true.
      end do
    end do
  end if
  call get_command_argument(2,path); open(newunit=output,file=trim(path),status='replace')
  call vector('scores',model%score_samples(query)); call vector('decision',model%decision_function(query))
  call vector('predict',real(model%predict(query),dp)); call vector('train',model%score_samples(x))
  call vector('sparse_scores',model%score_samples(sparse_query))
  call vector('sparse_decision',model%decision_function(sparse_query))
  call vector('sparse_predict',real(model%predict(sparse_query),dp))
  call vector('meta',[model%offset_,real(model%n_estimators_,dp),real(model%max_samples_,dp), &
    real(model%max_features_,dp),real(model%n_features_in_,dp)])
  do k=1,model%n_estimators_
    write(prefix,'(a,i0)') 'tree',k
    call vector(trim(prefix)//'_features',real(model%estimators_features_(k)%values,dp))
    call vector(trim(prefix)//'_samples',real(model%estimators_samples_(k)%values,dp))
    call vector(trim(prefix)//'_meta',real([model%estimators_(k)%random_state,model%estimators_(k)%get_depth(), &
      model%estimators_(k)%get_n_leaves()],dp))
    j=model%estimators_(k)%node_count_; allocate(values(j))
    do i=1,j
      values(i)=model%estimators_(k)%nodes_(i)%threshold
    end do
    call vector(trim(prefix)//'_threshold',values)
    do i=1,j
      values(i)=model%estimators_(k)%nodes_(i)%feature
    end do
    call vector(trim(prefix)//'_feature',values)
    do i=1,j
      values(i)=model%estimators_(k)%nodes_(i)%n_samples
    end do
    call vector(trim(prefix)//'_count',values)
    do i=1,j
      values(i)=model%estimators_(k)%nodes_(i)%value
    end do
    call vector(trim(prefix)//'_value',values)
    do i=1,j
      values(i)=model%estimators_(k)%nodes_(i)%impurity
    end do
    call vector(trim(prefix)//'_impurity',values); deallocate(values)
    call vector(trim(prefix)//'_importance',model%estimators_(k)%feature_importances_)
    if(extended)then
      call vector(trim(prefix)//'_left',real(model%estimators_(k)%nodes_(:j)%left,dp))
      call vector(trim(prefix)//'_right',real(model%estimators_(k)%nodes_(:j)%right,dp))
      call vector(trim(prefix)//'_mass',model%estimators_(k)%nodes_(:j)%weighted_n_samples)
      call vector(trim(prefix)//'_missing',real(merge(1,0,model%estimators_(k)%nodes_(:j)%missing_go_left),dp))
    end if
  end do
  close(output)
contains
  subroutine vector(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:)
    write(output,'(a,1x,*(es25.16e3,1x))') name,a
  end subroutine
end program
