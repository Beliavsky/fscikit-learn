program reference_forest_monotonic_driver
  use sklearn_common,only:dp,unique_labels
  use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor,random_forest_classifier,extra_trees_classifier
  use sklearn_tree,only:decision_tree_regressor,decision_tree_classifier,tree_probability
  use sklearn_sparse,only:csr_matrix
  implicit none
  class(random_forest_regressor),allocatable::reg
  class(random_forest_classifier),allocatable::clf
  type(tree_probability),allocatable::prob(:)
  type(csr_matrix)::path
  real(dp),allocatable::x(:,:),y(:,:),query(:,:),w(:),values(:,:),pr(:,:),weights(:)
  integer,allocatable::cst(:),labels(:,:),ptr(:),samples(:,:),leaves(:,:),classes(:)
  integer::cases,stage,kind,n,p,q,m,nt,warm,reset,seed,depth,budget,nf,leaf,boot,ns,oob,cw,nc,i,j,t
  real(dp)::alpha,fraction,decrease
  character(16)::criterion
  character(40)::key
  read(*,*)cases
  do stage=1,cases
    read(*,*)kind,n,p,q,m,nt,warm,reset,criterion,seed,depth,budget,nf,leaf,boot,ns,oob,cw,nc,alpha,fraction,decrease
    allocate(x(n,p),y(n,q),query(m,p),w(n))
    if(nc>=0)then
      allocate(cst(nc));if(nc>0)read(*,*)cst
    end if
    do i=1,n;read(*,*)x(i,:);end do
    do i=1,n;read(*,*)y(i,:);end do
    do i=1,m;read(*,*)query(i,:);end do
    read(*,*)w
    if(kind<2)then
      if(reset==1.and.allocated(reg))deallocate(reg)
      if(.not.allocated(reg))then
        if(kind==0)then
          allocate(random_forest_regressor::reg)
        else
          allocate(extra_trees_regressor::reg)
        end if
      end if
      reg%n_estimators=nt;reg%warm_start=warm==1;reg%criterion=criterion;reg%random_state=seed
      reg%max_depth=depth;reg%max_leaf_nodes=budget;reg%max_features=nf;reg%min_samples_leaf=leaf
      reg%max_samples=ns;call reg%set_bootstrap(boot==1);reg%oob_score=oob==1
      reg%ccp_alpha=alpha;reg%min_weight_fraction_leaf=fraction;reg%min_impurity_decrease=decrease
      if(allocated(reg%monotonic_cst))deallocate(reg%monotonic_cst)
      if(allocated(cst))reg%monotonic_cst=cst
      call reg%fit(x,y,w)
      call ivec('meta',[reg%n_features_in_,reg%n_outputs_,size(reg%estimators_)])
      values=reg%predict_multi(query);call rvec('prediction',reshape(transpose(values),[size(values)]))
      call rvec('importance',reg%feature_importances_)
      call ivec('seeds',reg%estimators_%random_state)
      samples=reg%estimators_samples();call ivec('samples',reshape(transpose(samples),[size(samples)]))
      leaves=reg%apply(query);call ivec('apply',reshape(transpose(leaves),[size(leaves)]))
      path=reg%decision_path(query,ptr)
      call ivec('path_ptr',path%indptr);call ivec('path_indices',path%indices);call ivec('node_ptr',ptr)
      if(allocated(reg%oob_counts_))then
        call ivec('oob_counts',reg%oob_counts_);call rvec('oob_score',[reg%oob_score_])
        if(reg%n_outputs_==1)then
          call rvec('oob',reg%oob_prediction_)
        else
          call rvec('oob',reshape(transpose(reg%oob_prediction_multi_),[size(reg%oob_prediction_multi_)]))
        end if
      end if
      do t=1,size(reg%estimators_)
        write(key,'(a,i0)')'tree',t;call reg_tree(trim(key),reg%estimators_(t))
      end do
    else
      if(reset==1.and.allocated(clf))deallocate(clf)
      if(.not.allocated(clf))then
        if(kind==2)then
          allocate(random_forest_classifier::clf)
        else
          allocate(extra_trees_classifier::clf)
        end if
      end if
      clf%n_estimators=nt;clf%warm_start=warm==1;clf%criterion=criterion;clf%random_state=seed
      clf%max_depth=depth;clf%max_leaf_nodes=budget;clf%max_features=nf;clf%min_samples_leaf=leaf
      clf%max_samples=ns;call clf%set_bootstrap(boot==1);clf%oob_score=oob==1
      clf%ccp_alpha=alpha;clf%min_weight_fraction_leaf=fraction;clf%min_impurity_decrease=decrease
      if(allocated(clf%monotonic_cst))deallocate(clf%monotonic_cst)
      if(allocated(cst))clf%monotonic_cst=cst
      if(allocated(clf%class_weight_values))deallocate(clf%class_weight_values)
      clf%class_weight='none'
      if(cw==1)clf%class_weight='balanced'
      if(cw==2)clf%class_weight='balanced_subsample'
      if(cw==3)then
        allocate(clf%class_weight_values);classes=unique_labels(int(y(:,1)))
        clf%class_weight_values%labels=classes
        clf%class_weight_values%weights=[(real(i,dp)+.25_dp,i=1,size(classes))]
      end if
      labels=int(y);call clf%fit(x,labels,w)
      call ivec('meta',[clf%n_features_in_,clf%n_outputs_,size(clf%estimators_)])
      call ivec('classes',clf%classes_)
      labels=clf%predict_multi(query);call ivec('prediction',reshape(transpose(labels),[size(labels)]))
      prob=clf%predict_proba_multi(query)
      do j=1,size(prob)
        write(key,'(a,i0)')'probability',j
        call rvec(trim(key),reshape(transpose(prob(j)%values),[size(prob(j)%values)]))
      end do
      call rvec('importance',clf%feature_importances_);call ivec('seeds',clf%estimators_%random_state)
      samples=clf%estimators_samples();call ivec('samples',reshape(transpose(samples),[size(samples)]))
      leaves=clf%apply(query);call ivec('apply',reshape(transpose(leaves),[size(leaves)]))
      path=clf%decision_path(query,ptr)
      call ivec('path_ptr',path%indptr);call ivec('path_indices',path%indices);call ivec('node_ptr',ptr)
      if(allocated(clf%oob_counts_))then
        call ivec('oob_counts',clf%oob_counts_);call rvec('oob_score',[clf%oob_score_])
        call rvec('oob',reshape(transpose(clf%oob_decision_function_),[size(clf%oob_decision_function_)]))
      end if
      do t=1,size(clf%estimators_)
        write(key,'(a,i0)')'tree',t;call class_tree(trim(key),clf%estimators_(t))
      end do
    end if
    print '(a)','END'
    deallocate(x,y,query,w);if(allocated(cst))deallocate(cst)
  end do
contains
  subroutine rvec(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(*,'(a,1x,i0)')name,size(a)
    write(*,'(*(es26.17e3,1x))')a
  end subroutine
  subroutine ivec(name,a)
    character(*),intent(in)::name
    integer,intent(in)::a(:)
    write(*,'(a,1x,i0)')name,size(a)
    write(*,'(*(i0,1x))')a
  end subroutine
  subroutine reg_tree(name,a)
    character(*),intent(in)::name
    class(decision_tree_regressor),intent(in)::a
    integer::i
    character(80)::value_key
    call ivec(name//'_meta',[a%node_count_,a%get_depth(),a%get_n_leaves(),a%n_features_in_,a%n_outputs_,a%max_features_])
    if(allocated(a%monotonic_cst))then
      call ivec(name//'_cst',a%monotonic_cst)
    else
      call ivec(name//'_cst',[integer::])
    end if
    do i=1,a%node_count_
      call node(name,i,a%nodes_(i)%left,a%nodes_(i)%right,a%nodes_(i)%feature,a%nodes_(i)%threshold, &
        a%nodes_(i)%n_samples,a%nodes_(i)%weighted_n_samples,a%nodes_(i)%impurity,a%nodes_(i)%missing_go_left)
      write(value_key,'(a,a,i0)')name,'_value',i;call rvec(trim(value_key),a%nodes_(i)%values)
    end do
    call rvec(name//'_importance',a%feature_importances_)
  end subroutine
  subroutine class_tree(name,a)
    character(*),intent(in)::name
    class(decision_tree_classifier),intent(in)::a
    integer::i
    character(80)::value_key
    call ivec(name//'_meta',[a%node_count_,a%get_depth(),a%get_n_leaves(),a%n_features_in_,a%n_outputs_,a%max_features_])
    if(allocated(a%monotonic_cst))then
      call ivec(name//'_cst',a%monotonic_cst)
    else
      call ivec(name//'_cst',[integer::])
    end if
    do i=1,a%node_count_
      call node(name,i,a%nodes_(i)%left,a%nodes_(i)%right,a%nodes_(i)%feature,a%nodes_(i)%threshold, &
        a%nodes_(i)%n_samples,a%nodes_(i)%weighted_n_samples,a%nodes_(i)%impurity,a%nodes_(i)%missing_go_left)
      write(value_key,'(a,a,i0)')name,'_value',i
      if(a%n_outputs_==1)then
        call rvec(trim(value_key),a%nodes_(i)%probability)
      else
        call rvec(trim(value_key),a%nodes_(i)%values)
      end if
    end do
    call rvec(name//'_importance',a%feature_importances_)
  end subroutine
  subroutine node(name,i,left,right,feature,threshold,n,mass,impurity,missing)
    character(*),intent(in)::name
    integer,intent(in)::i,left,right,feature,n
    real(dp),intent(in)::threshold,mass,impurity
    logical,intent(in)::missing
    character(80)::label
    write(label,'(a,a,i0)')name,'_node',i
    call rvec(trim(label),[real(left,dp),real(right,dp),real(feature,dp),threshold,real(n,dp),mass,impurity, &
                          real(merge(1,0,missing.and.left/=0),dp)])
  end subroutine
end program
