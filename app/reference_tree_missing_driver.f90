program reference_tree_missing_driver
 use sklearn_common,only:dp
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor,tree_probability,tree_pruning_path, &
                       extra_tree_classifier,extra_tree_regressor
 use sklearn_sparse,only:csr_matrix
 use sklearn_class_weight,only:class_weight_map
 implicit none
 class(decision_tree_classifier),allocatable::classifier
 class(decision_tree_regressor),allocatable::regressor
 type(tree_probability),allocatable::probabilities(:)
 type(tree_pruning_path)::path
 type(csr_matrix)::graph
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),w(:),predicted(:,:)
 integer,allocatable::labels(:,:),answer(:,:)
 integer::count,case_id,n,p,q,nq,kind,seed,depth,budget,leaf,nf,weighted,i,j,k
 real(dp)::alpha,fraction
 character(16)::criterion
 character(16)::mode
 integer,allocatable::constraints(:)
 type(class_weight_map),allocatable::weight_maps(:)
 integer::constraint_count,weight_mode,map_count,key_count
 call get_command_argument(1,mode)
 read(*,*)count
 do case_id=1,count
  read(*,*)n,p,q,nq,kind,criterion,seed,depth,budget,leaf,nf,weighted,alpha,fraction
  allocate(x(n,p),y(n,q),query(nq,p),w(n))
  if(mode=='monotonic')then
   allocate(constraints(p));read(*,*)constraints
  end if
  weight_mode=0
  if(mode=='class_weight')then
   read(*,*)constraint_count,weight_mode
   if(constraint_count>=0)then
    allocate(constraints(constraint_count));if(constraint_count>0)read(*,*)constraints
   end if
   if(weight_mode>=2)then
    map_count=1;if(weight_mode==3)map_count=q
    if(weight_mode==4)map_count=0
    allocate(weight_maps(map_count))
    do j=1,map_count
     read(*,*)key_count;allocate(weight_maps(j)%labels(key_count),weight_maps(j)%weights(key_count))
     if(key_count>0)then
      read(*,*)weight_maps(j)%labels;read(*,*)weight_maps(j)%weights
     end if
    end do
   end if
  end if
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,n;read(*,*)y(i,:);end do
  do i=1,nq;read(*,*)query(i,:);end do
  read(*,*)w
  if(mod(kind,2)==0)then
   if(kind==4)then
    allocate(extra_tree_classifier::classifier)
   else
    allocate(decision_tree_classifier::classifier)
   end if
   classifier%random_thresholds=kind/=0
   if(allocated(constraints))classifier%monotonic_cst=constraints
   if(weight_mode==1)classifier%class_weight='balanced'
   if(weight_mode==2)classifier%class_weight_values=weight_maps(1)
   if(weight_mode==3.or.weight_mode==4)classifier%class_weight_values_multi=weight_maps
   classifier%criterion=criterion;classifier%random_state=seed;classifier%max_depth=depth
   classifier%max_leaf_nodes=budget;classifier%min_samples_leaf=leaf;classifier%max_features=nf
   classifier%ccp_alpha=alpha;classifier%min_weight_fraction_leaf=fraction
   labels=int(y)
   if(weighted==1)then
    if(q==1)then
     call classifier%fit(x,labels(:,1),w);path=classifier%cost_complexity_pruning_path(x,labels(:,1),w)
    else
     call classifier%fit(x,labels,w);path=classifier%cost_complexity_pruning_path(x,labels,w)
    end if
   else
    if(q==1)then
     call classifier%fit(x,labels(:,1));path=classifier%cost_complexity_pruning_path(x,labels(:,1))
    else
     call classifier%fit(x,labels);path=classifier%cost_complexity_pruning_path(x,labels)
    end if
   end if
   answer=classifier%predict_multi(query);probabilities=classifier%predict_proba_multi(query)
   write(*,*)classifier%node_count_,classifier%get_depth(),classifier%get_n_leaves()
   do i=1,classifier%node_count_
    associate(a=>classifier%nodes_(i))
     write(*,*)a%left,a%right,a%feature,a%threshold,a%n_samples, &
               a%weighted_n_samples,a%impurity,merge(1,0,a%missing_go_left)
     if(q==1)then
      write(*,*)a%probability
     else
      write(*,*)a%values
     end if
    end associate
   end do
   write(*,*)transpose(answer)
   write(*,*)classifier%apply(query)
   write(*,*)classifier%feature_importances_
   do k=1,q
    write(*,*)classifier%classes_multi_(k)%values
    write(*,*)transpose(probabilities(k)%values)
   end do
   graph=classifier%decision_path(query);deallocate(classifier)
  else
   if(kind==5)then
    allocate(extra_tree_regressor::regressor)
   else
    allocate(decision_tree_regressor::regressor)
   end if
   regressor%random_thresholds=kind/=1
   if(allocated(constraints))regressor%monotonic_cst=constraints
   regressor%criterion=criterion;regressor%random_state=seed;regressor%max_depth=depth
   regressor%max_leaf_nodes=budget;regressor%min_samples_leaf=leaf;regressor%max_features=nf
   regressor%ccp_alpha=alpha;regressor%min_weight_fraction_leaf=fraction
   if(weighted==1)then
    if(q==1)then
     call regressor%fit(x,y(:,1),w);path=regressor%cost_complexity_pruning_path(x,y(:,1),w)
    else
     call regressor%fit(x,y,w);path=regressor%cost_complexity_pruning_path(x,y,w)
    end if
   else
    if(q==1)then
     call regressor%fit(x,y(:,1));path=regressor%cost_complexity_pruning_path(x,y(:,1))
    else
     call regressor%fit(x,y);path=regressor%cost_complexity_pruning_path(x,y)
    end if
   end if
   write(*,*)regressor%node_count_,regressor%get_depth(),regressor%get_n_leaves()
   do i=1,regressor%node_count_
    associate(a=>regressor%nodes_(i))
     write(*,*)a%left,a%right,a%feature,a%threshold,a%n_samples, &
               a%weighted_n_samples,a%impurity,merge(1,0,a%missing_go_left)
     write(*,*)a%values
    end associate
   end do
   predicted=regressor%predict_multi(query);write(*,*)transpose(predicted)
   write(*,*)regressor%apply(query)
   write(*,*)regressor%feature_importances_
   graph=regressor%decision_path(query);deallocate(regressor)
  end if
  write(*,*)graph%indptr
  write(*,*)graph%indices
  write(*,*)path%ccp_alphas
  write(*,*)path%impurities
  write(*,'(a)')'END'
  deallocate(x,y,query,w)
  if(allocated(constraints))deallocate(constraints)
  if(allocated(weight_maps))deallocate(weight_maps)
 end do
end program
