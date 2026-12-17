program reference_tree_streams
 use sklearn,only:dp,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,tree_pruning_path
 use sklearn_tree,only:tree_probability
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 implicit none
 class(decision_tree_classifier),allocatable::classifier
 class(decision_tree_regressor),allocatable::regressor
 type(csr_matrix)::a,graph
 type(csc_matrix)::c
 type(tree_pruning_path)::path
 type(tree_probability),allocatable::prob(:),logprob(:)
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 type(legacy_random_state)::probe
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),w(:),fit_weight(:),packed(:)
 integer,allocatable::yc(:,:)
 integer::input,output,n,p,q,role,kind,form,scenario,weighted,cache,steps,step,storage,selected,path_selected,i,j,k,t
 integer(int64)::seed64
 real(dp)::discard
 character(512)::file
 character(32)::stage,key
 call get_command_argument(1,file)
 if(trim(file)=='invalid')then
  call invalid_target();stop
 end if
 open(newunit=input,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=output,file=trim(file),status='replace')
 read(input,*)n,p,role,kind,form,scenario,weighted,seed64,cache,steps
 q=1;if(form==2)q=2
 allocate(x(n,p),y(n,q),w(n),query(7,p))
 do i=1,n
  read(input,*)x(i,:),y(i,:),w(i)
 end do
 do i=1,7
  read(input,*)query(i,:)
 end do
 yc=int(y)
 if(scenario/=2)then
  a=csr_from_dense(x);c=csc_from_csr(a)
 end if
 if(weighted==1)fit_weight=w
 call models()
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 do step=1,steps
  read(input,*)storage,selected,path_selected;write(stage,'(i0,a)')step,'_'
  classifier%random_state=7;regressor%random_state=7
  if(selected==0)then
   call train()
  else
   chosen=>rng;if(selected==2)chosen=>other
   classifier%random_state=-1;regressor%random_state=-1;call train(chosen)
  end if
  if(role==0)then
   call vector('meta',real([classifier%node_count_,classifier%n_features_in_,classifier%n_outputs_,classifier%max_features_,classifier%get_depth(),classifier%get_n_leaves()],dp))
   call matrix('prediction',real(classifier%predict_multi(query),dp))
   prob=classifier%predict_proba_multi(query);logprob=classifier%predict_log_proba_multi(query)
   call vector('nclasses',real(classifier%n_classes_,dp))
   do k=1,q
    write(key,'(a,i0)')'classes',k;call vector(trim(key),real(classifier%classes_multi_(k)%values,dp))
    write(key,'(a,i0)')'proba',k;call matrix(trim(key),prob(k)%values)
    write(key,'(a,i0)')'log_proba',k;call matrix(trim(key),logprob(k)%values)
   end do
   call tree_fields(classifier%nodes_(:classifier%node_count_)%threshold,classifier%nodes_(:classifier%node_count_)%feature,classifier%nodes_(:classifier%node_count_)%left,classifier%nodes_(:classifier%node_count_)%right,classifier%nodes_(:classifier%node_count_)%n_samples,classifier%nodes_(:classifier%node_count_)%weighted_n_samples,classifier%nodes_(:classifier%node_count_)%impurity,classifier%nodes_(:classifier%node_count_)%missing_go_left,classifier%feature_importances_)
   allocate(packed(classifier%node_count_*sum(classifier%n_classes_)))
   do i=1,classifier%node_count_
    if(classifier%n_outputs_==1)then
     packed((i-1)*sum(classifier%n_classes_)+1:i*sum(classifier%n_classes_))=classifier%nodes_(i)%probability
    else
     packed((i-1)*sum(classifier%n_classes_)+1:i*sum(classifier%n_classes_))=classifier%nodes_(i)%values
    end if
   end do
   call vector('values',packed);deallocate(packed)
   call vector('apply',real(classifier%apply(query),dp));graph=classifier%decision_path(query)
  else
   call vector('meta',real([regressor%node_count_,regressor%n_features_in_,regressor%n_outputs_,regressor%max_features_,regressor%get_depth(),regressor%get_n_leaves()],dp))
   call matrix('prediction',regressor%predict_multi(query))
   call tree_fields(regressor%nodes_(:regressor%node_count_)%threshold,regressor%nodes_(:regressor%node_count_)%feature,regressor%nodes_(:regressor%node_count_)%left,regressor%nodes_(:regressor%node_count_)%right,regressor%nodes_(:regressor%node_count_)%n_samples,regressor%nodes_(:regressor%node_count_)%weighted_n_samples,regressor%nodes_(:regressor%node_count_)%impurity,regressor%nodes_(:regressor%node_count_)%missing_go_left,regressor%feature_importances_)
   allocate(packed(regressor%node_count_*q))
   do i=1,regressor%node_count_
    packed((i-1)*q+1:i*q)=regressor%nodes_(i)%values
   end do
   call vector('values',packed);deallocate(packed)
   call vector('apply',real(regressor%apply(query),dp));graph=regressor%decision_path(query)
  end if
  call vector('path_indptr',real(graph%indptr,dp));call vector('path_indices',real(graph%indices,dp));call vector('path_data',graph%data)
  classifier%random_state=7;regressor%random_state=7
  if(path_selected==0)then
   call pruning()
  else
   chosen=>rng;if(path_selected==2)chosen=>other
   classifier%random_state=-1;regressor%random_state=-1;call pruning(chosen)
  end if
  call vector('alphas',path%ccp_alphas);call vector('impurities',path%impurities)
  if(role==0)then
   call matrix('after_prediction',real(classifier%predict_multi(query),dp));call vector('after_meta',real([classifier%node_count_,classifier%n_outputs_],dp))
  else
   call matrix('after_prediction',regressor%predict_multi(query));call vector('after_meta',real([regressor%node_count_,regressor%n_outputs_],dp))
  end if
  do j=1,3
   write(key,'(a,i0)')'tail',j;call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j;call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine models()
  if(kind==0)then
   allocate(decision_tree_classifier::classifier);allocate(decision_tree_regressor::regressor)
  else
   allocate(extra_tree_classifier::classifier);allocate(extra_tree_regressor::regressor)
  end if
  classifier%max_depth=4;regressor%max_depth=4;classifier%max_features=2;regressor%max_features=2
  if(scenario==1)then
   classifier%criterion='entropy';regressor%criterion='absolute_error'
   if(weighted==1)classifier%class_weight='balanced'
   classifier%max_leaf_nodes=6;regressor%max_leaf_nodes=6;classifier%ccp_alpha=.005_dp;regressor%ccp_alpha=.005_dp
  else if(scenario==3)then
   classifier%criterion='log_loss';regressor%criterion='poisson'
   classifier%monotonic_cst=[1,0,-1,0];regressor%monotonic_cst=[1,0,-1,0]
  end if
 end subroutine
 subroutine train(state)
  type(legacy_random_state),optional,intent(inout)::state
  select case(storage)
  case(0)
   if(role==0)then
    if(form==0)then
     call classifier%fit(x,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(x,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(x,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(x,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(1)
   if(role==0)then
    if(form==0)then
     call classifier%fit(a,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(a,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(a,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(a,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(2)
   if(role==0)then
    if(form==0)then
     call classifier%fit(c,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     call classifier%fit(c,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     call regressor%fit(c,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     call regressor%fit(c,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  end select
 end subroutine
 subroutine pruning(state)
  type(legacy_random_state),optional,intent(in)::state
  select case(storage)
  case(0)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(x,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(x,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(x,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(x,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(1)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(a,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(a,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(a,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(a,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  case(2)
   if(role==0)then
    if(form==0)then
     path=classifier%cost_complexity_pruning_path(c,yc(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=classifier%cost_complexity_pruning_path(c,yc,sample_weight=fit_weight,random_state=state)
    end if
   else
    if(form==0)then
     path=regressor%cost_complexity_pruning_path(c,y(:,1),sample_weight=fit_weight,random_state=state)
    else
     path=regressor%cost_complexity_pruning_path(c,y,sample_weight=fit_weight,random_state=state)
    end if
   end if
  end select
 end subroutine
 subroutine tree_fields(threshold,feature,left,right,count,mass,impurity,missing,importance)
  real(dp),intent(in)::threshold(:),mass(:),impurity(:),importance(:)
  integer,intent(in)::feature(:),left(:),right(:),count(:)
  logical,intent(in)::missing(:)
  call vector('threshold',threshold);call vector('feature',real(feature,dp));call vector('left',real(left,dp));call vector('right',real(right,dp))
  call vector('count',real(count,dp));call vector('mass',mass);call vector('impurity',impurity);call vector('missing',real(merge(1,0,missing),dp));call vector('importance',importance)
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
 subroutine invalid_target()
  call get_command_argument(2,file);read(file,*)kind
  call get_command_argument(3,file);read(file,*)form
  call get_command_argument(4,file);read(file,*)storage
  call get_command_argument(5,file);read(file,*)t
  call get_command_argument(6,file);read(file,*)selected
  n=13;p=4;q=1;if(form==2)q=2
  role=1;scenario=0;allocate(x(n,p),y(n,q),yc(n,q));x=1;y=2;yc=0
  y(1,1)=ieee_value(0._dp,ieee_quiet_nan)
  if(t==1)y(1,1)=ieee_value(0._dp,ieee_positive_inf)
  if(t==2)y(1,1)=ieee_value(0._dp,ieee_negative_inf)
  a=csr_from_dense(x);c=csc_from_csr(a);call models();call rng%seed(42)
  if(selected==1)then
   regressor%random_state=-1;call train(rng)
  else
   regressor%random_state=42;call train()
  end if
  print *,'INVALID_TARGET_ACCEPTED'
 end subroutine
end program
