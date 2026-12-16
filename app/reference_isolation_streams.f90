program reference_isolation_streams
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_common,only:dp
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 implicit none
 type(isolation_forest)::model
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::selected_rng
 real(dp),allocatable::x(:,:),query(:,:),w(:),values(:),z(:,:)
 integer,allocatable::labels(:)
 integer::n,p,nq,boot,steps,cache,step,selected,op,warm,input,output,i,j,k
 integer(int64)::seed64
 real(dp)::discard
 character(512)::path
 character(32)::prefix,stage
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 read(input,*)n,p,nq,boot,steps,seed64,cache
 read(input,*)model%max_samples,model%max_features,model%max_samples_fraction,model%max_features_fraction,model%contamination
 allocate(x(n,p),query(nq,p),w(n))
 do i=1,n
  read(input,*)x(i,:),w(i)
 end do
 do i=1,nq
  read(input,*)query(i,:)
 end do
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 model%bootstrap=boot==1
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 do step=1,steps
  read(input,*)model%n_estimators,warm,selected,op
  model%warm_start=warm==1;write(stage,'(i0,a)')step,'_'
  if(selected==0)then
   model%random_state=7
   if(op==0)then
    call model%fit(x,w)
   else
    labels=model%fit_predict(x,w)
   end if
  else
   model%random_state=-1;selected_rng=>rng
   if(selected==2)selected_rng=>other
   if(op==0)then
    call model%fit(x,w,random_state=selected_rng)
   else
    labels=model%fit_predict(x,w,random_state=selected_rng)
   end if
  end if
  if(op==1)call vector('fit_predict',real(labels,dp))
  call vector('scores',model%score_samples(query)); call vector('decision',model%decision_function(query))
  call vector('predict',real(model%predict(query),dp)); call vector('train',model%score_samples(x))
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
 subroutine vector(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(output,'(a,1x,*(es25.16e3,1x))')trim(stage)//name,a
 end subroutine
end program
