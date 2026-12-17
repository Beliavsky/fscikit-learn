program reference_forest_streams
 use sklearn,only:dp,random_forest_classifier,extra_trees_classifier,random_forest_regressor,extra_trees_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use sklearn_tree,only:tree_probability
 use iso_fortran_env,only:int64
 implicit none
 class(random_forest_classifier),allocatable::fc
 class(random_forest_regressor),allocatable::fr
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),w(:),fit_weight(:),packed(:)
 integer,allocatable::yc(:,:)
 integer::input,output,n,p,q,kind,boot,setting,weighted,cache,steps,step,storage,selected,nt,warm,i,j,k,width,at
 integer(int64)::seed64
 real(dp)::discard
 character(512)::path
 character(32)::stage,key,prefix
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)n,p,q,kind,boot,setting,weighted,seed64,cache,steps
 allocate(x(n,p),y(n,q),w(n),query(7,p))
 do i=1,n
  read(input,*)x(i,:),y(i,:),w(i)
 end do
 do i=1,7
  read(input,*)query(i,:)
 end do
 yc=int(y);a=csr_from_dense(x);c=csc_from_csr(a)
 if(weighted==1)fit_weight=w
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 select case(kind)
 case(0);allocate(random_forest_classifier::fc)
 case(1);allocate(extra_trees_classifier::fc)
 case(2);allocate(random_forest_regressor::fr)
 case(3);allocate(extra_trees_regressor::fr)
 end select
 if(allocated(fc))then
  call fc%set_bootstrap(boot==1);fc%oob_score=boot==1;fc%max_depth=4
  if(setting==1)then
   fc%criterion='entropy';fc%class_weight='balanced_subsample';fc%min_samples_leaf=2
   call fc%set_max_features(.7_dp)
   if(boot==1)call fc%set_max_samples(.7_dp)
  end if
 else
  call fr%set_bootstrap(boot==1);fr%oob_score=boot==1;fr%max_depth=4
  if(setting==1)then
   fr%criterion='poisson';fr%min_samples_leaf=2;call fr%set_max_features(.7_dp)
   if(boot==1)call fr%set_max_samples(.7_dp)
  end if
 end if
 do step=1,steps
  read(input,*)nt,warm,storage,selected
  write(stage,'(i0,a)')step,'_'
  if(allocated(fc))then
   fc%n_estimators=nt;fc%warm_start=warm==1;fc%random_state=7
   if(selected==0)then
    call train_classifier()
   else
    chosen=>rng;if(selected==2)chosen=>other
    fc%random_state=-1;call train_classifier(chosen)
   end if
   call emit_classifier()
  else
   fr%n_estimators=nt;fr%warm_start=warm==1;fr%random_state=7
   if(selected==0)then
    call train_regressor()
   else
    chosen=>rng;if(selected==2)chosen=>other
    fr%random_state=-1;call train_regressor(chosen)
   end if
   call emit_regressor()
  end if
  do j=1,3
   write(key,'(a,i0)')'tail',j
   call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j
   call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine train_classifier(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(q==1)then
    call fc%fit(x,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(x,yc,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(q==1)then
    call fc%fit(a,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(a,yc,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(q==1)then
    call fc%fit(c,yc(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fc%fit(c,yc,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
 subroutine train_regressor(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(q==1)then
    call fr%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(x,y,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(q==1)then
    call fr%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(a,y,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(q==1)then
    call fr%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call fr%fit(c,y,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
 subroutine emit_classifier()
  type(tree_probability),allocatable::prob(:)
  call vector('meta',real([fc%n_features_in_,fc%n_outputs_,size(fc%estimators_)],dp))
  call vector('classes_width',real(fc%n_classes_multi_,dp))
  do k=1,q
   write(key,'(a,i0)')'classes',k;call vector(trim(key),real(fc%classes_multi_(k)%values,dp))
  end do
  call matrix('prediction',real(fc%predict_multi(query),dp));prob=fc%predict_proba_multi(query)
  do k=1,q
   write(key,'(a,i0)')'proba',k;call matrix(trim(key),prob(k)%values)
  end do
  call matrix('apply',real(fc%apply(query),dp));call matrix('samples',real(fc%estimators_samples(),dp))
  call vector('importance',fc%feature_importances_);call vector('seeds',real(fc%estimators_%random_state,dp))
  if(boot==1)then
   call vector('oob_score',[fc%oob_score_]);call vector('oob_counts',real(fc%oob_counts_,dp))
   do k=1,q
    write(key,'(a,i0)')'oob',k
    if(q==1)then
     call matrix(trim(key),fc%oob_decision_function_)
    else
     call matrix(trim(key),fc%oob_decision_function_multi_(k)%values)
    end if
   end do
  end if
  width=sum(fc%n_classes_multi_)
  do i=1,nt
   write(prefix,'(a,i0,a)')'tree',i,'_'
   j=fc%estimators_(i)%node_count_
   call vector(trim(prefix)//'meta',real([j,fc%estimators_(i)%get_depth(),fc%estimators_(i)%get_n_leaves()],dp))
   call vector(trim(prefix)//'threshold',fc%estimators_(i)%nodes_(:j)%threshold)
   call vector(trim(prefix)//'feature',real(fc%estimators_(i)%nodes_(:j)%feature,dp))
   call vector(trim(prefix)//'left',real(fc%estimators_(i)%nodes_(:j)%left,dp))
   call vector(trim(prefix)//'right',real(fc%estimators_(i)%nodes_(:j)%right,dp))
   call vector(trim(prefix)//'count',real(fc%estimators_(i)%nodes_(:j)%n_samples,dp))
   call vector(trim(prefix)//'mass',fc%estimators_(i)%nodes_(:j)%weighted_n_samples)
   call vector(trim(prefix)//'impurity',fc%estimators_(i)%nodes_(:j)%impurity)
   allocate(packed(width*j))
   do k=1,j
    if(q==1)then
     packed((k-1)*width+1:k*width)=fc%estimators_(i)%nodes_(k)%probability
    else
     packed((k-1)*width+1:k*width)=fc%estimators_(i)%nodes_(k)%values
    end if
   end do
   call vector(trim(prefix)//'values',packed);deallocate(packed)
   call vector(trim(prefix)//'importance',fc%estimators_(i)%feature_importances_)
  end do
 end subroutine
 subroutine emit_regressor()
  call vector('meta',real([fr%n_features_in_,fr%n_outputs_,size(fr%estimators_)],dp))
  call matrix('prediction',fr%predict_multi(query));call matrix('apply',real(fr%apply(query),dp))
  call matrix('samples',real(fr%estimators_samples(),dp));call vector('importance',fr%feature_importances_)
  call vector('seeds',real(fr%estimators_%random_state,dp))
  if(boot==1)then
   call vector('oob_score',[fr%oob_score_]);call vector('oob_counts',real(fr%oob_counts_,dp))
   if(q==1)then
    call vector('oob',fr%oob_prediction_)
   else
    call matrix('oob',fr%oob_prediction_multi_)
   end if
  end if
  do i=1,nt
   write(prefix,'(a,i0,a)')'tree',i,'_';j=fr%estimators_(i)%node_count_
   call vector(trim(prefix)//'meta',real([j,fr%estimators_(i)%get_depth(),fr%estimators_(i)%get_n_leaves()],dp))
   call vector(trim(prefix)//'threshold',fr%estimators_(i)%nodes_(:j)%threshold)
   call vector(trim(prefix)//'feature',real(fr%estimators_(i)%nodes_(:j)%feature,dp))
   call vector(trim(prefix)//'left',real(fr%estimators_(i)%nodes_(:j)%left,dp))
   call vector(trim(prefix)//'right',real(fr%estimators_(i)%nodes_(:j)%right,dp))
   call vector(trim(prefix)//'count',real(fr%estimators_(i)%nodes_(:j)%n_samples,dp))
   call vector(trim(prefix)//'mass',fr%estimators_(i)%nodes_(:j)%weighted_n_samples)
   call vector(trim(prefix)//'impurity',fr%estimators_(i)%nodes_(:j)%impurity)
   allocate(packed(q*j))
   do k=1,j
    if(q==1)then
     packed(k)=fr%estimators_(i)%nodes_(k)%value
    else
     packed((k-1)*q+1:k*q)=fr%estimators_(i)%nodes_(k)%values
    end if
   end do
   call vector(trim(prefix)//'values',packed);deallocate(packed)
   call vector(trim(prefix)//'importance',fr%estimators_(i)%feature_importances_)
  end do
 end subroutine
 subroutine vector(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:)
  write(output,'(a,1x,*(es25.17e3,1x))')trim(stage)//name,values
 end subroutine
 subroutine matrix(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:,:)
  call vector(name,reshape(transpose(values),[size(values)]))
 end subroutine
end program
