program reference_isolation_storage
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_common,only:dp
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 implicit none
 type(isolation_forest)::model
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::selected_rng
 real(dp),allocatable::x(:,:),query(:,:),w(:),values(:),z(:,:)
 integer,allocatable::labels(:)
 type(csr_matrix)::a,q
 type(csc_matrix)::c,d
 integer::storage,query_storage
 integer::n,p,nq,boot,steps,cache,step,selected,op,warm,input,output,i,j,k
 integer(int64)::seed64
 real(dp)::discard
 character(512)::path
 character(32)::prefix,stage
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 read(input,*)n,p,nq,boot,steps,seed64,cache
 read(input,*)model%max_samples,model%max_features,model%max_samples_fraction,model%max_features_fraction,model%contamination
 allocate(w(n));read(input,*)w
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 model%bootstrap=boot==1
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 do step=1,steps
  read(input,*)model%n_estimators,warm,selected,op,storage,query_storage
  call read_matrix(storage,n,p,x,a,c);call read_matrix(query_storage,nq,p,query,q,d)
  model%warm_start=warm==1;write(stage,'(i0,a)')step,'_'
  if(storage==0)then
   if(selected==0)then
    model%random_state=7
    if(op==0)then
     call model%fit(x,w)
    else
     labels=model%fit_predict(x,w)
    end if
   else if(selected==1)then
    model%random_state=-1
    if(op==0)then
     call model%fit(x,w,random_state=rng)
    else
     labels=model%fit_predict(x,w,random_state=rng)
    end if
   else if(selected==2)then
    model%random_state=-1
    if(op==0)then
     call model%fit(x,w,random_state=other)
    else
     labels=model%fit_predict(x,w,random_state=other)
    end if
   end if
   call vector('train',model%score_samples(x))
  else if(storage==1)then
   if(selected==0)then
    model%random_state=7
    if(op==0)then
     call model%fit(a,w)
    else
     labels=model%fit_predict(a,w)
    end if
   else if(selected==1)then
    model%random_state=-1
    if(op==0)then
     call model%fit(a,w,random_state=rng)
    else
     labels=model%fit_predict(a,w,random_state=rng)
    end if
   else if(selected==2)then
    model%random_state=-1
    if(op==0)then
     call model%fit(a,w,random_state=other)
    else
     labels=model%fit_predict(a,w,random_state=other)
    end if
   end if
   call vector('train',model%score_samples(a))
   call emit_csr('input',a)
  else if(storage==2)then
   if(selected==0)then
    model%random_state=7
    if(op==0)then
     call model%fit(c,w)
    else
     labels=model%fit_predict(c,w)
    end if
   else if(selected==1)then
    model%random_state=-1
    if(op==0)then
     call model%fit(c,w,random_state=rng)
    else
     labels=model%fit_predict(c,w,random_state=rng)
    end if
   else if(selected==2)then
    model%random_state=-1
    if(op==0)then
     call model%fit(c,w,random_state=other)
    else
     labels=model%fit_predict(c,w,random_state=other)
    end if
   end if
   call vector('train',model%score_samples(c))
   call emit_csc('input',c)
  end if
  if(op==1)call vector('fit_predict',real(labels,dp))
  if(query_storage==0)then
   call vector('scores',model%score_samples(query));call vector('decision',model%decision_function(query))
   call vector('predict',real(model%predict(query),dp))
  else if(query_storage==1)then
   call vector('scores',model%score_samples(q));call vector('decision',model%decision_function(q))
   call vector('predict',real(model%predict(q),dp))
   call emit_csr('input_query',q)
  else if(query_storage==2)then
   call vector('scores',model%score_samples(d));call vector('decision',model%decision_function(d))
   call vector('predict',real(model%predict(d),dp))
   call emit_csc('input_query',d)
  end if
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
    if(.true.)then
      call vector(trim(prefix)//'_left',real(model%estimators_(k)%nodes_(:j)%left,dp))
      call vector(trim(prefix)//'_right',real(model%estimators_(k)%nodes_(:j)%right,dp))
      call vector(trim(prefix)//'_mass',model%estimators_(k)%nodes_(:j)%weighted_n_samples)
      call vector(trim(prefix)//'_missing',real(merge(1,0,model%estimators_(k)%nodes_(:j)%missing_go_left),dp))
    end if
  end do

  do j=1,3
   write(prefix,'(a,i0)')'tail',j
   call vector(trim(prefix),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(prefix,'(a,i0)')'other',j
   call vector(trim(prefix),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine read_matrix(form,n,p,dense,csr,csc)
  integer,intent(in)::form,n,p
  real(dp),allocatable,intent(out)::dense(:,:)
  type(csr_matrix),intent(out)::csr
  type(csc_matrix),intent(out)::csc
  integer::row,count
  if(form==0)then
   allocate(dense(n,p))
   do row=1,n
    read(input,*)dense(row,:)
   end do
  else
   allocate(dense(0,p));read(input,*)count
   if(form==1)then
    csr%n_rows=n;csr%n_cols=p
    allocate(csr%indptr(n+1),csr%indices(count),csr%data(count))
    read(input,*)csr%indptr;read(input,*)csr%indices;read(input,*)csr%data
   else
    csc%n_rows=n;csc%n_cols=p
    allocate(csc%indptr(p+1),csc%indices(count),csc%data(count))
    read(input,*)csc%indptr;read(input,*)csc%indices;read(input,*)csc%data
   end if
  end if
 end subroutine
 subroutine emit_csr(name,matrix)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::matrix
  call vector(name//'_shape',real([matrix%n_rows,matrix%n_cols],dp))
  call vector(name//'_indptr',real(matrix%indptr,dp))
  call vector(name//'_indices',real(matrix%indices,dp));call vector(name//'_data',matrix%data)
 end subroutine
 subroutine emit_csc(name,matrix)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::matrix
  call vector(name//'_shape',real([matrix%n_rows,matrix%n_cols],dp))
  call vector(name//'_indptr',real(matrix%indptr,dp))
  call vector(name//'_indices',real(matrix%indices,dp));call vector(name//'_data',matrix%data)
 end subroutine
 subroutine vector(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(output,'(a,1x,*(es25.16e3,1x))')trim(stage)//name,a
 end subroutine
end program
