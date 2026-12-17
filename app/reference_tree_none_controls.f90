program reference_tree_none_controls
 use sklearn,only:dp,decision_tree_classifier,extra_tree_classifier,decision_tree_regressor,extra_tree_regressor,random_forest_classifier,extra_trees_classifier,random_forest_regressor,extra_trees_regressor,adaboost_classifier,adaboost_regressor,gradient_boosting_classifier,gradient_boosting_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,pipeline,grid_search_cv
 use sklearn_parameter_space,only:parameter_set,param,parameter_value
 use sklearn_search_adapters,only:set_search_params,labels=>search_labels,regression=>search_regression,probabilities=>search_probabilities
 implicit none
 class(*),allocatable::model,wrapped
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(parameter_set)::parameters
 type(grid_search_cv)::search
 type(parameter_value)::value
 real(dp),allocatable::x(:,:),y(:),query(:,:),w(:),packed(:)
 integer,allocatable::yc(:),candidate_flags(:,:)
 integer::n,p,job,kind,storage,nested,mask,weighted,seed,input,output,i,j,k,at,tree_index
 logical::classifier
 character(512)::file
 character(64)::parameter_prefix
 character(32)::prefix
 character(14),parameter::names(3)=[character(14)::'max_depth','max_features','max_leaf_nodes']
 call get_command_argument(1,file);open(newunit=input,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=output,file=trim(file),status='replace')
 read(input,*)n,p,job,kind,storage,nested,mask,weighted,seed
 allocate(x(n,p),y(n),query(7,p));if(weighted==1)allocate(w(n))
 do i=1,n
  read(input,*)x(i,:),y(i)
 end do
 if(weighted==1)read(input,*)w
 do i=1,7
  read(input,*)query(i,:)
 end do
 close(input);yc=int(y);a=csr_from_dense(x);c=csc_from_csr(a)
 classifier=kind<8.and.mod(kind,4)<2.or.kind==8.or.kind==10
 select case(kind)
 case(0);allocate(decision_tree_classifier::model)
 case(1);allocate(extra_tree_classifier::model)
 case(2);allocate(decision_tree_regressor::model)
 case(3);allocate(extra_tree_regressor::model)
 case(4);allocate(random_forest_classifier::model)
 case(5);allocate(extra_trees_classifier::model)
 case(6);allocate(random_forest_regressor::model)
 case(7);allocate(extra_trees_regressor::model)
 case(8);allocate(adaboost_classifier::model)
 case(9);allocate(adaboost_regressor::model)
 case(10);allocate(gradient_boosting_classifier::model)
 case(11);allocate(gradient_boosting_regressor::model)
 end select
 select type(m=>model)
 class is(decision_tree_classifier);m%random_state=seed
 class is(decision_tree_regressor);m%random_state=seed
 class is(random_forest_classifier);m%random_state=seed;m%n_estimators=3;call m%set_bootstrap(.false.)
 class is(random_forest_regressor);m%random_state=seed;m%n_estimators=3;call m%set_bootstrap(.false.)
 type is(adaboost_classifier);m%random_state=seed;m%n_estimators=3;m%learning_rate=.7_dp
 type is(adaboost_regressor);m%random_state=seed;m%n_estimators=3;m%learning_rate=.7_dp
 type is(gradient_boosting_classifier);m%random_state=seed;m%n_estimators=3;m%learning_rate=.2_dp
 type is(gradient_boosting_regressor);m%random_state=seed;m%n_estimators=3;m%learning_rate=.2_dp
 end select
 parameter_prefix='';if(kind==8.or.kind==9)parameter_prefix='estimator__'
 if(nested==1)then
  allocate(pipeline::wrapped)
  select type(pip=>wrapped)
  type is(pipeline)
   allocate(pip%steps(1));pip%steps(1)%name='model';call move_alloc(model,pip%steps(1)%model)
  end select
  call move_alloc(wrapped,model);parameter_prefix='model__'//trim(parameter_prefix)
 end if
 allocate(parameters%items(3))
 do i=1,3
  parameters%items(i)%name=trim(parameter_prefix)//trim(names(i));parameters%items(i)%value=param(2)
 end do
 parameters%items(2)%value=param(1)
 call set_search_params(model,parameters)
 prefix=''
 if(job==0)then
  do i=1,3
   parameters%items(i)%value=param()
   if(.not.btest(mask,i-1))then
    select case(i)
    case(1);parameters%items(i)%value=param(2)
    case(2);parameters%items(i)%value=param(1)
    case(3);parameters%items(i)%value=param(4)
    end select
   end if
  end do
  call set_search_params(model,parameters);call train();call snapshot(model)
 else
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  do i=1,3
   search%param_grid(1)%axes(i)%name=trim(parameter_prefix)//trim(names(i))
   select case(i)
   case(1);search%param_grid(1)%axes(i)%values=[param(),param(2)]
   case(2);search%param_grid(1)%axes(i)%values=[param(),param(1)]
   case(3);search%param_grid(1)%axes(i)%values=[param(),param(4)]
   end select
  end do
  search%cv=3;search%return_train_score=.true.;search%scoring='neg_mean_squared_error'
  if(classifier)search%scoring='accuracy'
  if(classifier)then
   call search%fit(x,yc,w)
  else
   call search%fit(x,y,w)
  end if
  call vector('search_meta',real([search%best_index_,search%n_splits_,size(search%cv_results_%params)],dp))
  call vector('best_score',[search%best_score_]);call vector('mean_test',search%cv_results_%mean_test_score(:,1));call vector('std_test',search%cv_results_%std_test_score(:,1))
  call matrix('split_test',search%cv_results_%split_test_score(:,:,1));call matrix('split_train',search%cv_results_%split_train_score(:,:,1))
  call vector('ranks',real(search%cv_results_%rank_test_score(:,1),dp));allocate(candidate_flags(size(search%cv_results_%params),3))
  do i=1,size(search%cv_results_%params)
   do j=1,3
    value=search%cv_results_%params(i)%get(trim(parameter_prefix)//trim(names(j)));candidate_flags(i,j)=merge(1,0,value%kind==5)
   end do
  end do
  call matrix('candidate_none',real(candidate_flags,dp));call snapshot(search%best_estimator_)
 end if
 close(output)
contains
 subroutine train()
  select type(m=>model)
  class is(decision_tree_classifier)
   select case(storage)
   case(0);call m%fit(x,yc,sample_weight=w)
   case(1);call m%fit(a,yc,sample_weight=w)
   case(2);call m%fit(c,yc,sample_weight=w)
   end select
  class is(decision_tree_regressor)
   select case(storage)
   case(0);call m%fit(x,y,sample_weight=w)
   case(1);call m%fit(a,y,sample_weight=w)
   case(2);call m%fit(c,y,sample_weight=w)
   end select
  class is(random_forest_classifier)
   select case(storage)
   case(0);call m%fit(x,yc,sample_weight=w)
   case(1);call m%fit(a,yc,sample_weight=w)
   case(2);call m%fit(c,yc,sample_weight=w)
   end select
  class is(random_forest_regressor)
   select case(storage)
   case(0);call m%fit(x,y,sample_weight=w)
   case(1);call m%fit(a,y,sample_weight=w)
   case(2);call m%fit(c,y,sample_weight=w)
   end select
  type is(adaboost_classifier)
   select case(storage)
   case(0);call m%fit(x,yc,sample_weight=w)
   case(1);call m%fit(a,yc,sample_weight=w)
   case(2);call m%fit(c,yc,sample_weight=w)
   end select
  type is(adaboost_regressor)
   select case(storage)
   case(0);call m%fit(x,y,sample_weight=w)
   case(1);call m%fit(a,y,sample_weight=w)
   case(2);call m%fit(c,y,sample_weight=w)
   end select
  type is(gradient_boosting_classifier)
   select case(storage)
   case(0);call m%fit(x,yc,sample_weight=w)
   case(1);call m%fit(a,yc,sample_weight=w)
   case(2);call m%fit(c,yc,sample_weight=w)
   end select
  type is(gradient_boosting_regressor)
   select case(storage)
   case(0);call m%fit(x,y,sample_weight=w)
   case(1);call m%fit(a,y,sample_weight=w)
   case(2);call m%fit(c,y,sample_weight=w)
   end select
  type is(pipeline)
   if(classifier)then
    if(storage==0)then
     call m%fit(x,yc,sample_weight=w)
    else
     call m%fit(a,yc,sample_weight=w)
    end if
   else
    if(storage==0)then
     call m%fit(x,y,sample_weight=w)
    else
     call m%fit(a,y,sample_weight=w)
    end if
   end if
  end select
 end subroutine
 recursive subroutine snapshot(m)
  class(*),intent(in)::m
  integer::it,cl
  select type(m)
  type is(pipeline)
   call snapshot(m%steps(1)%model);return
  end select
  prefix=''
  if(classifier)then
   call vector('prediction',real(labels(m,query),dp));call matrix('proba',probabilities(m,query))
  else
   call vector('prediction',regression(m,query))
  end if
  select type(m)
  class is(decision_tree_classifier)
   call limits(m%max_depth,m%max_leaf_nodes);call dump_class(m)
  class is(decision_tree_regressor)
   call limits(m%max_depth,m%max_leaf_nodes);call dump_reg(m)
  class is(random_forest_classifier)
   call limits(m%max_depth,m%max_leaf_nodes)
   do it=1,size(m%estimators_)
    write(prefix,'(a,i0,a)')'member',it,'_';call dump_class(m%estimators_(it))
   end do
  class is(random_forest_regressor)
   call limits(m%max_depth,m%max_leaf_nodes)
   do it=1,size(m%estimators_)
    write(prefix,'(a,i0,a)')'member',it,'_';call dump_reg(m%estimators_(it))
   end do
  type is(adaboost_classifier)
   call limits(m%max_depth,m%max_leaf_nodes);call vector('weights',m%estimator_weights_);call vector('errors',m%estimator_errors_)
   do it=1,size(m%estimators_)
    write(prefix,'(a,i0,a)')'member',it,'_';call dump_class(m%estimators_(it))
   end do
  type is(adaboost_regressor)
   call limits(m%max_depth,m%max_leaf_nodes);call vector('weights',m%estimator_weights_);call vector('errors',m%estimator_errors_)
   do it=1,size(m%estimators_)
    write(prefix,'(a,i0,a)')'member',it,'_';call dump_reg(m%estimators_(it))
   end do
  type is(gradient_boosting_classifier)
   call limits(m%max_depth,m%max_leaf_nodes);call vector('train_score',m%train_score_);tree_index=0
   do it=1,size(m%estimators_,1)
    do cl=1,size(m%estimators_,2)
     tree_index=tree_index+1;write(prefix,'(a,i0,a)')'member',tree_index,'_';call dump_reg(m%estimators_(it,cl))
    end do
   end do
  type is(gradient_boosting_regressor)
   call limits(m%max_depth,m%max_leaf_nodes);call vector('train_score',m%train_score_)
   do it=1,size(m%estimators_)
    write(prefix,'(a,i0,a)')'member',it,'_';call dump_reg(m%estimators_(it))
   end do
  end select
 end subroutine
 subroutine limits(depth,leaves)
  integer,intent(in)::depth,leaves
  call vector('controls',real([depth,leaves],dp))
 end subroutine
 subroutine dump_class(m)
  class(decision_tree_classifier),intent(in)::m
  integer::ix,nn,nc
  nn=m%node_count_;nc=size(m%classes_)
  call vector('meta',real([nn,m%get_depth(),m%get_n_leaves(),m%max_features_,m%max_depth,m%max_leaf_nodes],dp))
  call fields(m%nodes_(:nn)%feature,m%nodes_(:nn)%left,m%nodes_(:nn)%right,m%nodes_(:nn)%threshold,m%nodes_(:nn)%impurity,m%nodes_(:nn)%weighted_n_samples,m%feature_importances_)
  allocate(packed(nn*nc))
  do ix=1,nn
   packed((ix-1)*nc+1:ix*nc)=m%nodes_(ix)%probability
  end do
  call vector('values',packed);deallocate(packed)
 end subroutine
 subroutine dump_reg(m)
  class(decision_tree_regressor),intent(in)::m
  integer::nn
  nn=m%node_count_;call vector('meta',real([nn,m%get_depth(),m%get_n_leaves(),m%max_features_,m%max_depth,m%max_leaf_nodes],dp))
  call fields(m%nodes_(:nn)%feature,m%nodes_(:nn)%left,m%nodes_(:nn)%right,m%nodes_(:nn)%threshold,m%nodes_(:nn)%impurity,m%nodes_(:nn)%weighted_n_samples,m%feature_importances_)
  call vector('values',m%nodes_(:nn)%value)
 end subroutine
 subroutine fields(feature,left,right,threshold,impurity,mass,importance)
  integer,intent(in)::feature(:),left(:),right(:)
  real(dp),intent(in)::threshold(:),impurity(:),mass(:),importance(:)
  call vector('feature',real(feature,dp));call vector('left',real(left,dp));call vector('right',real(right,dp));call vector('threshold',threshold)
  call vector('impurity',impurity);call vector('mass',mass);call vector('importance',importance)
 end subroutine
 subroutine vector(name,v)
  character(*),intent(in)::name
  real(dp),intent(in)::v(:)
  write(output,'(a,1x,*(es25.17e3,1x))')trim(prefix)//name,v
 end subroutine
 subroutine matrix(name,v)
  character(*),intent(in)::name
  real(dp),intent(in)::v(:,:)
  call vector(name,reshape(transpose(v),[size(v)]))
 end subroutine
end program
