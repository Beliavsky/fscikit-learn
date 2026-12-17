program reference_unlimited_depth
 use sklearn,only:dp,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor,random_forest_classifier,random_forest_regressor,extra_trees_classifier,extra_trees_regressor,unlimited_tree_depth,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,tree_pruning_path
 use sklearn_search_adapters,only:set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_common,only:require
 implicit none
 class(*),allocatable::model
 type(csr_matrix)::a,graph
 type(csc_matrix)::c
 type(parameter_set)::parameters
 type(tree_pruning_path)::path
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),fit_weight(:),packed(:)
 integer,allocatable::yc(:,:)
 integer::n,p,q,kind,form,storage,mode,seed,weighted,input,output,i,j,k
 real(dp)::alpha
 character(512)::file
 character(32)::prefix,key
 call get_command_argument(1,file)
 if(trim(file)=='stress')then
  call stress();stop
 end if
 open(newunit=input,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=output,file=trim(file),status='replace')
 read(input,*)n,p,kind,form,storage,mode,seed,weighted,alpha
 q=1;if(form==2)q=2
 allocate(x(n,p),y(n,q),query(7,p))
 if(weighted==1)allocate(fit_weight(n))
 do i=1,n
  read(input,*)x(i,:),y(i,:)
 end do
 if(weighted==1)read(input,*)fit_weight
 do i=1,7
  read(input,*)query(i,:)
 end do
 close(input);yc=int(y);a=csr_from_dense(x);c=csc_from_csr(a)
 select case(kind)
 case(0);allocate(decision_tree_classifier::model)
 case(1);allocate(extra_tree_classifier::model)
 case(2);allocate(decision_tree_regressor::model)
 case(3);allocate(extra_tree_regressor::model)
 case(4);allocate(random_forest_classifier::model)
 case(5);allocate(extra_trees_classifier::model)
 case(6);allocate(random_forest_regressor::model)
 case(7);allocate(extra_trees_regressor::model)
 end select
 allocate(parameters%items(1));parameters%items(1)%name='max_depth'
 if(mode/=0)then
  parameters%items(1)%value=param(7);call set_search_params(model,parameters)
  if(mode==1)then
   parameters%items(1)%value=param(100)
  else if(mode==2)then
   parameters%items(1)%value=param()
  end if
  call set_search_params(model,parameters)
 end if
 select type(m=>model)
 class is(decision_tree_classifier);m%random_state=seed;m%ccp_alpha=alpha
 class is(decision_tree_regressor);m%random_state=seed;m%ccp_alpha=alpha
 class is(random_forest_classifier);m%random_state=seed;m%ccp_alpha=alpha;m%n_estimators=2;call m%set_bootstrap(.false.)
 class is(random_forest_regressor);m%random_state=seed;m%ccp_alpha=alpha;m%n_estimators=2;call m%set_bootstrap(.false.)
 end select
 call train()
 prefix=''
 select type(m=>model)
 class is(decision_tree_classifier)
  call dump_classifier(m)
 class is(decision_tree_regressor)
  call dump_regressor(m)
 class is(random_forest_classifier)
  call vector('ensemble_meta',real([size(m%estimators_),m%n_features_in_,m%n_outputs_,m%max_depth],dp))
  call matrix('prediction',real(m%predict_multi(query),dp));call matrix('training',real(m%predict_multi(x),dp));call vector('importance',m%feature_importances_)
  do i=1,size(m%estimators_)
   write(prefix,'(a,i0,a)')'member',i,'_';call dump_classifier(m%estimators_(i))
  end do
 class is(random_forest_regressor)
  call vector('ensemble_meta',real([size(m%estimators_),m%n_features_in_,m%n_outputs_,m%max_depth],dp))
  call matrix('prediction',m%predict_multi(query));call matrix('training',m%predict_multi(x));call vector('importance',m%feature_importances_)
  do i=1,size(m%estimators_)
   write(prefix,'(a,i0,a)')'member',i,'_';call dump_regressor(m%estimators_(i))
  end do
 end select
 close(output)
contains
 subroutine train()
  select type(m=>model)
  class is(decision_tree_classifier)
   select case(storage)
   case(0)
    if(form==0)then
     call m%fit(x,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(x,yc,sample_weight=fit_weight)
    end if
   case(1)
    if(form==0)then
     call m%fit(a,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(a,yc,sample_weight=fit_weight)
    end if
   case(2)
    if(form==0)then
     call m%fit(c,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(c,yc,sample_weight=fit_weight)
    end if
   end select
  class is(decision_tree_regressor)
   select case(storage)
   case(0)
    if(form==0)then
     call m%fit(x,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(x,y,sample_weight=fit_weight)
    end if
   case(1)
    if(form==0)then
     call m%fit(a,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(a,y,sample_weight=fit_weight)
    end if
   case(2)
    if(form==0)then
     call m%fit(c,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(c,y,sample_weight=fit_weight)
    end if
   end select
  class is(random_forest_classifier)
   select case(storage)
   case(0)
    if(form==0)then
     call m%fit(x,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(x,yc,sample_weight=fit_weight)
    end if
   case(1)
    if(form==0)then
     call m%fit(a,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(a,yc,sample_weight=fit_weight)
    end if
   case(2)
    if(form==0)then
     call m%fit(c,yc(:,1),sample_weight=fit_weight)
    else
     call m%fit(c,yc,sample_weight=fit_weight)
    end if
   end select
  class is(random_forest_regressor)
   select case(storage)
   case(0)
    if(form==0)then
     call m%fit(x,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(x,y,sample_weight=fit_weight)
    end if
   case(1)
    if(form==0)then
     call m%fit(a,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(a,y,sample_weight=fit_weight)
    end if
   case(2)
    if(form==0)then
     call m%fit(c,y(:,1),sample_weight=fit_weight)
    else
     call m%fit(c,y,sample_weight=fit_weight)
    end if
   end select
  end select
 end subroutine
 subroutine dump_classifier(m)
  class(decision_tree_classifier),intent(in)::m
  integer::at,width
  call vector('meta',real([m%node_count_,m%n_features_in_,m%n_outputs_,m%max_depth,m%random_state,m%get_depth(),m%get_n_leaves()],dp))
  call matrix('prediction',real(m%predict_multi(query),dp));call matrix('training',real(m%predict_multi(x),dp))
  call fields(m%nodes_(:m%node_count_)%left,m%nodes_(:m%node_count_)%right,m%nodes_(:m%node_count_)%feature,m%nodes_(:m%node_count_)%n_samples,m%nodes_(:m%node_count_)%threshold,m%nodes_(:m%node_count_)%weighted_n_samples,m%nodes_(:m%node_count_)%impurity,m%feature_importances_)
  width=sum(m%n_classes_);allocate(packed(m%node_count_*width))
  do at=1,m%node_count_
   if(m%n_outputs_==1)then
    packed((at-1)*width+1:at*width)=m%nodes_(at)%probability
   else
    packed((at-1)*width+1:at*width)=m%nodes_(at)%values
   end if
  end do
  call vector('values',packed);deallocate(packed)
  call vector('apply',real(m%apply(query),dp));graph=m%decision_path(query);call vector('path_indices',real(graph%indices,dp));call vector('path_indptr',real(graph%indptr,dp))
 end subroutine
 subroutine dump_regressor(m)
  class(decision_tree_regressor),intent(in)::m
  integer::at
  call vector('meta',real([m%node_count_,m%n_features_in_,m%n_outputs_,m%max_depth,m%random_state,m%get_depth(),m%get_n_leaves()],dp))
  call matrix('prediction',m%predict_multi(query));call matrix('training',m%predict_multi(x))
  call fields(m%nodes_(:m%node_count_)%left,m%nodes_(:m%node_count_)%right,m%nodes_(:m%node_count_)%feature,m%nodes_(:m%node_count_)%n_samples,m%nodes_(:m%node_count_)%threshold,m%nodes_(:m%node_count_)%weighted_n_samples,m%nodes_(:m%node_count_)%impurity,m%feature_importances_)
  allocate(packed(m%node_count_*m%n_outputs_))
  do at=1,m%node_count_
   packed((at-1)*m%n_outputs_+1:at*m%n_outputs_)=m%nodes_(at)%values
  end do
  call vector('values',packed);deallocate(packed)
  call vector('apply',real(m%apply(query),dp));graph=m%decision_path(query);call vector('path_indices',real(graph%indices,dp));call vector('path_indptr',real(graph%indptr,dp))
 end subroutine
 subroutine fields(left,right,feature,count,threshold,mass,impurity,importance)
  integer,intent(in)::left(:),right(:),feature(:),count(:)
  real(dp),intent(in)::threshold(:),mass(:),impurity(:),importance(:)
  call vector('left',real(left,dp));call vector('right',real(right,dp));call vector('feature',real(feature,dp));call vector('count',real(count,dp))
  call vector('threshold',threshold);call vector('mass',mass);call vector('impurity',impurity);call vector('importance',importance)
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
 subroutine stress()
  type(decision_tree_classifier)::tc
  type(decision_tree_regressor)::tr
  real(dp)::sx(2049,1),sy(2049)
  integer::sc(2049),at
  do at=1,2049
   sx(at,1)=real(at-1,dp);sc(at)=mod(at,2);sy(at)=real(sc(at),dp)
  end do
  tc%random_state=42;tr%random_state=42;tc%ccp_alpha=1.e-15_dp;tr%ccp_alpha=1.e-15_dp
  call tc%fit(sx,sc);call tr%fit(sx,sy)
  call require(tc%get_depth()==2048.and.tr%get_depth()==2048,'unbounded iterative tree growth reaches depth 2048')
  call require(all(tc%predict(sx)==sc).and.all(tr%predict(sx)==sy),'deep tree predictions are exact')
  print *,'Deep iterative trees: PASS',tc%get_depth(),tr%get_depth(),tc%node_count_,tr%node_count_
 end subroutine
end program
