program reference_bagging_streams
 use sklearn,only:dp,bagging_classifier,bagging_regressor,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 implicit none
 type(bagging_classifier)::bc
 type(bagging_regressor)::br
 type(decision_tree_classifier)::tc
 type(decision_tree_regressor)::tr
 type(extra_tree_classifier)::ec
 type(extra_tree_regressor)::er
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),w(:),fit_weight(:),packed(:)
 integer,allocatable::yc(:)
 integer::input,output,n,p,q,role,boot,bootf,weighted,basekind,profile,cache,steps,step,nt,warm,storage,selected,i,j,k
 integer(int64)::seed64
 real(dp)::discard
 character(512)::path
 character(32)::stage,key,prefix
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)n,p,q,role,boot,bootf,weighted,basekind,profile,seed64,cache,steps
 allocate(x(n,p),y(n,q),w(n),query(7,p))
 do i=1,n
  read(input,*)x(i,:),y(i,:),w(i)
 end do
 do i=1,7
  read(input,*)query(i,:)
 end do
 yc=int(y(:,1));a=csr_from_dense(x);c=csc_from_csr(a)
 if(weighted==1)fit_weight=w
 tc%max_depth=3;tr%max_depth=3;ec%max_depth=3;er%max_depth=3
 tc%random_state=37;tr%random_state=37;ec%random_state=37;er%random_state=37
 if(basekind==0)then
  allocate(bc%estimator,source=tc);allocate(br%estimator,source=tr)
 else
  allocate(bc%estimator,source=ec);allocate(br%estimator,source=er)
 end if
 bc%bootstrap=boot==1;br%bootstrap=boot==1;bc%bootstrap_features=bootf==1;br%bootstrap_features=bootf==1
 bc%oob_score=profile==1;br%oob_score=profile==1
 bc%max_samples_fraction=.65_dp;br%max_samples_fraction=.65_dp
 bc%max_features_fraction=.75_dp;br%max_features_fraction=.75_dp
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 do step=1,steps
  read(input,*)nt,warm,storage,selected;write(stage,'(i0,a)')step,'_'
  bc%n_estimators=nt;br%n_estimators=nt;bc%warm_start=warm==1;br%warm_start=warm==1
  bc%random_state=7;br%random_state=7
  if(selected==0)then
   call train()
  else
   chosen=>rng;if(selected==2)chosen=>other
   bc%random_state=-1;br%random_state=-1;call train(chosen)
  end if
  if(role==0)then
   call vector('meta',real([bc%n_estimators_,bc%n_features_in_,bc%max_samples_,bc%max_features_,1],dp))
   call vector('seeds',real(bc%seeds_,dp));call vector('classes',real(bc%classes_,dp))
   call vector('prediction',real(bc%predict(query),dp));call matrix('proba',bc%predict_proba(query))
   if(profile==1)then
    call matrix('oob',bc%oob_decision_function_);call vector('oob_score',[bc%oob_score_])
   end if
   do i=1,nt
    write(prefix,'(a,i0,a)')'member',i,'_'
    call vector(trim(prefix)//'features',real(bc%estimators_features_(i)%values,dp))
    call vector(trim(prefix)//'samples',real(bc%estimators_samples_(i)%values,dp))
    select type(node=>bc%estimators_(i)%estimator)
    class is(decision_tree_classifier)
     j=node%node_count_;call vector(trim(prefix)//'meta',real([node%random_state,j,node%get_depth(),node%get_n_leaves(),node%n_outputs_],dp))
     call vector(trim(prefix)//'threshold',node%nodes_(:j)%threshold);call vector(trim(prefix)//'feature',real(node%nodes_(:j)%feature,dp))
     call vector(trim(prefix)//'left',real(node%nodes_(:j)%left,dp));call vector(trim(prefix)//'right',real(node%nodes_(:j)%right,dp))
     call vector(trim(prefix)//'count',real(node%nodes_(:j)%n_samples,dp));call vector(trim(prefix)//'mass',node%nodes_(:j)%weighted_n_samples)
     call vector(trim(prefix)//'impurity',node%nodes_(:j)%impurity);call vector(trim(prefix)//'importance',node%feature_importances_)
     allocate(packed(j*size(node%classes_)))
     do k=1,j
      packed((k-1)*size(node%classes_)+1:k*size(node%classes_))=node%nodes_(k)%probability
     end do
     call vector(trim(prefix)//'values',packed);deallocate(packed)
    end select
   end do
  else
   call vector('meta',real([br%n_estimators_,br%n_features_in_,br%max_samples_,br%max_features_,br%n_outputs_],dp))
   call vector('seeds',real(br%seeds_,dp));call matrix('prediction',br%predict_matrix(query))
   if(profile==1)then
    call vector('oob',br%oob_prediction_);call vector('oob_score',[br%oob_score_])
   end if
   do i=1,nt
    write(prefix,'(a,i0,a)')'member',i,'_'
    call vector(trim(prefix)//'features',real(br%estimators_features_(i)%values,dp))
    call vector(trim(prefix)//'samples',real(br%estimators_samples_(i)%values,dp))
    select type(node=>br%estimators_(i)%estimator)
    class is(decision_tree_regressor)
     j=node%node_count_;call vector(trim(prefix)//'meta',real([node%random_state,j,node%get_depth(),node%get_n_leaves(),node%n_outputs_],dp))
     call vector(trim(prefix)//'threshold',node%nodes_(:j)%threshold);call vector(trim(prefix)//'feature',real(node%nodes_(:j)%feature,dp))
     call vector(trim(prefix)//'left',real(node%nodes_(:j)%left,dp));call vector(trim(prefix)//'right',real(node%nodes_(:j)%right,dp))
     call vector(trim(prefix)//'count',real(node%nodes_(:j)%n_samples,dp));call vector(trim(prefix)//'mass',node%nodes_(:j)%weighted_n_samples)
     call vector(trim(prefix)//'impurity',node%nodes_(:j)%impurity);call vector(trim(prefix)//'importance',node%feature_importances_)
     allocate(packed(j*q))
     do k=1,j
      if(q==1)then
       packed(k)=node%nodes_(k)%value
      else
       packed((k-1)*q+1:k*q)=node%nodes_(k)%values
      end if
     end do
     call vector(trim(prefix)//'values',packed);deallocate(packed)
    end select
   end do
  end if
  do j=1,3
   write(key,'(a,i0)')'tail',j;call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j;call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine train(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(role==0)then
    call bc%fit(x,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(x,y,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(role==0)then
    call bc%fit(a,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(a,y,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(role==0)then
    call bc%fit(c,yc,sample_weight=fit_weight,random_state=state)
   else if(role==1)then
    call br%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
   else
    call br%fit(c,y,sample_weight=fit_weight,random_state=state)
   end if
  end select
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
