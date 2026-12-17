program reference_adaboost_streams
 use sklearn,only:dp,adaboost_classifier,adaboost_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 implicit none
 type(adaboost_classifier)::bc
 type(adaboost_regressor)::br
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 real(dp),allocatable::x(:,:),y(:),query(:,:),w(:),fit_weight(:),packed(:)
 integer,allocatable::yc(:)
 integer::input,output,n,p,role,splitter,weighted,profile,loss,depth,cache,steps,step,nt,storage,selected,i,j,k
 integer(int64)::seed64
 real(dp)::discard
 character(512)::path
 character(32)::stage,key,prefix
 character(12),parameter::losses(3)=[character(12)::'linear','square','exponential']
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)n,p,role,splitter,weighted,profile,loss,depth,seed64,cache,steps
 allocate(x(n,p),y(n),w(n),query(7,p))
 do i=1,n
  read(input,*)x(i,:),y(i),w(i)
 end do
 do i=1,7
  read(input,*)query(i,:)
 end do
 yc=int(y);a=csr_from_dense(x);c=csc_from_csr(a)
 if(weighted==1)fit_weight=w
 bc%max_depth=depth;br%max_depth=depth;bc%max_features=2;br%max_features=2
 bc%learning_rate=.7_dp;br%learning_rate=.7_dp;bc%tree_random_state=37;br%tree_random_state=37
 if(splitter==1)then
  bc%splitter='random';br%splitter='random'
 end if
 br%loss=losses(loss+1)
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 do step=1,steps
  read(input,*)nt,storage,selected;write(stage,'(i0,a)')step,'_'
  bc%n_estimators=nt;br%n_estimators=nt;bc%random_state=7;br%random_state=7
  if(selected==0)then
   call train()
  else
   chosen=>rng;if(selected==2)chosen=>other
   bc%random_state=-1;br%random_state=-1;call train(chosen)
  end if
  if(role==0)then
   call vector('meta',real([bc%n_estimators_,bc%n_features_in_,bc%n_classes_],dp))
   call vector('classes',real(bc%classes_,dp));call vector('weights',bc%estimator_weights_);call vector('errors',bc%estimator_errors_)
   call vector('importance',bc%feature_importances_);call vector('prediction',real(bc%predict(query),dp))
   call matrix('proba',bc%predict_proba(query));call matrix('log_proba',bc%predict_log_proba(query))
   call matrix('decision',bc%decision_function(query));call matrix('staged',real(bc%staged_predict(query),dp))
   do i=1,bc%n_estimators_
    write(prefix,'(a,i0,a)')'member',i,'_';call classifier_tree(bc%estimators_(i))
   end do
  else
   call vector('meta',real([br%n_estimators_,br%n_features_in_,0],dp))
   call vector('weights',br%estimator_weights_);call vector('errors',br%estimator_errors_);call vector('importance',br%feature_importances_)
   call vector('prediction',br%predict(query));call matrix('staged',br%staged_predict(query))
   do i=1,br%n_estimators_
    write(prefix,'(a,i0,a)')'member',i,'_';call regressor_tree(br%estimators_(i))
   end do
  end if
  do j=1,3
   write(key,'(a,i0)')'tail',j;call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j;call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
  flush(output)
 end do
 close(input);close(output)
contains
 subroutine train(state)
  type(legacy_random_state),optional,target,intent(inout)::state
  select case(storage)
  case(0)
   if(role==0)then
    call bc%fit(x,yc,sample_weight=fit_weight,random_state=state)
   else
    call br%fit(x,y,sample_weight=fit_weight,random_state=state)
   end if
  case(1)
   if(role==0)then
    call bc%fit(a,yc,sample_weight=fit_weight,random_state=state)
   else
    call br%fit(a,y,sample_weight=fit_weight,random_state=state)
   end if
  case(2)
   if(role==0)then
    call bc%fit(c,yc,sample_weight=fit_weight,random_state=state)
   else
    call br%fit(c,y,sample_weight=fit_weight,random_state=state)
   end if
  end select
 end subroutine
 subroutine classifier_tree(node)
  class(decision_tree_classifier),intent(in)::node
  j=node%node_count_;call vector(trim(prefix)//'meta',real([node%random_state,j,node%get_depth(),node%get_n_leaves()],dp))
  call tree_fields(node%nodes_(:j)%threshold,node%nodes_(:j)%feature,node%nodes_(:j)%left,node%nodes_(:j)%right,node%nodes_(:j)%n_samples,node%nodes_(:j)%weighted_n_samples,node%nodes_(:j)%impurity,node%feature_importances_)
  call vector(trim(prefix)//'classes',real(node%classes_,dp));allocate(packed(j*size(node%classes_)))
  do k=1,j
   packed((k-1)*size(node%classes_)+1:k*size(node%classes_))=node%nodes_(k)%probability
  end do
  call vector(trim(prefix)//'values',packed);deallocate(packed)
 end subroutine
 subroutine regressor_tree(node)
  class(decision_tree_regressor),intent(in)::node
  j=node%node_count_;call vector(trim(prefix)//'meta',real([node%random_state,j,node%get_depth(),node%get_n_leaves()],dp))
  call tree_fields(node%nodes_(:j)%threshold,node%nodes_(:j)%feature,node%nodes_(:j)%left,node%nodes_(:j)%right,node%nodes_(:j)%n_samples,node%nodes_(:j)%weighted_n_samples,node%nodes_(:j)%impurity,node%feature_importances_)
  call vector(trim(prefix)//'values',node%nodes_(:j)%value)
 end subroutine
 subroutine tree_fields(threshold,feature,left,right,count,mass,impurity,importance)
  real(dp),intent(in)::threshold(:),mass(:),impurity(:),importance(:)
  integer,intent(in)::feature(:),left(:),right(:),count(:)
  call vector(trim(prefix)//'threshold',threshold);call vector(trim(prefix)//'feature',real(feature,dp))
  call vector(trim(prefix)//'left',real(left,dp));call vector(trim(prefix)//'right',real(right,dp));call vector(trim(prefix)//'count',real(count,dp))
  call vector(trim(prefix)//'mass',mass);call vector(trim(prefix)//'impurity',impurity);call vector(trim(prefix)//'importance',importance)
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
