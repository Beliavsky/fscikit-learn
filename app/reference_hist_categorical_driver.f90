program reference_hist_categorical_driver
  use sklearn_common, only: dp
  use sklearn_hist_gradient_boosting
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  implicit none
  type(hist_gradient_boosting_regressor) :: reg
  type(hist_gradient_boosting_classifier) :: clf
  real(dp), allocatable :: x(:,:),q(:,:),y(:),w(:),raw(:,:),query(:,:),staged(:,:,:),proba(:,:)
  integer, allocatable :: labels(:),monotonic(:)
  integer :: cat_mode,cat_count,level_change,node,bit
  integer, allocatable :: cat_mask(:),cat_indices(:)
  real(dp), allocatable :: original_x(:,:),recursive(:,:)
  integer :: mode,ng,ig,nf,changed,validation_count,initial_count,initial_early,initial_seed
  real(dp) :: validation_fraction,initial_validation,lowest,highest
  integer :: kind,n,p,m,iterations,leaves,depth,min_leaf,bins,seed,early,patience,weighted,balanced,warm,j,k
  real(dp) :: rate,l2,tol,quantile,fraction,initial_fraction
  character(48) :: scoring,initial_scoring
  character(24) :: early_mode,initial_mode
  character(24) :: loss
  read(*,*) kind,n,p,m,iterations,leaves,depth,min_leaf,bins,seed,early,patience,weighted,balanced,warm
  read(*,*) loss,rate,l2,tol,quantile
  allocate(x(n,p),q(m,p),y(n),w(n),labels(n),monotonic(p))
  do j=1,n
    read(*,*) x(j,:)
  end do
  do j=1,m
    read(*,*) q(j,:)
  end do
  if(kind==0) then
    read(*,*) y
  else
    read(*,*) labels
  end if
  read(*,*) w;read(*,*) monotonic
  read(*,*) validation_fraction,validation_count,initial_validation,initial_count,initial_early,initial_seed
  reg%validation_fraction=validation_fraction;clf%validation_fraction=validation_fraction
  reg%validation_count=validation_count;clf%validation_count=validation_count
  read(*,*) fraction,initial_fraction
  reg%max_features=fraction;clf%max_features=fraction
  read(*,*) mode,ng,changed
  select case(mode)
  case(1);reg%interaction_cst='no_interactions';clf%interaction_cst='no_interactions'
  case(2);reg%interaction_cst='pairwise';clf%interaction_cst='pairwise'
  case(3)
    allocate(reg%interaction_groups(ng),clf%interaction_groups(ng))
    do ig=1,ng
      read(*,*) nf
      allocate(reg%interaction_groups(ig)%features(nf))
      if(nf>0) read(*,*) reg%interaction_groups(ig)%features
      clf%interaction_groups(ig)=reg%interaction_groups(ig)
    end do
  end select
  read(*,*) scoring,initial_scoring,early_mode,initial_mode
  reg%scoring=scoring;clf%scoring=scoring
  reg%early_stopping_mode=early_mode;clf%early_stopping_mode=early_mode
  allocate(cat_mask(p));cat_mask=0
  read(*,*) cat_mode,level_change
  if(cat_mode==1) then
    read(*,*) cat_mask
    reg%categorical_features=cat_mask/=0;clf%categorical_features=cat_mask/=0
  else if(cat_mode==2) then
    read(*,*) cat_count
    allocate(cat_indices(cat_count));if(cat_count>0) read(*,*) cat_indices
    reg%categorical_indices=cat_indices;clf%categorical_indices=cat_indices
    do j=1,cat_count
      cat_mask(cat_indices(j))=1
    end do
  end if
  reg%max_iter=iterations;clf%max_iter=iterations
  reg%max_leaf_nodes=leaves;clf%max_leaf_nodes=leaves
  reg%max_depth=depth;clf%max_depth=depth
  reg%min_samples_leaf=min_leaf;clf%min_samples_leaf=min_leaf
  reg%max_bins=bins;clf%max_bins=bins
  reg%random_state=seed;clf%random_state=seed
  reg%early_stopping=early/=0;clf%early_stopping=early/=0
  reg%n_iter_no_change=patience;clf%n_iter_no_change=patience
  reg%learning_rate=rate;clf%learning_rate=rate;reg%l2_regularization=l2;clf%l2_regularization=l2
  reg%tol=tol;clf%tol=tol
  if(any(monotonic/=0)) then
    reg%monotonic_cst=monotonic;clf%monotonic_cst=monotonic
  end if
  reg%loss=loss;clf%loss=loss;reg%quantile=quantile
  if(balanced/=0) clf%class_weight='balanced'
  if(warm>0) then
    reg%max_iter=warm;clf%max_iter=warm
    if(changed/=0) then
      reg%interaction_cst='none';clf%interaction_cst='none'
      if(allocated(reg%interaction_groups)) deallocate(reg%interaction_groups,clf%interaction_groups)
    end if
    reg%early_stopping=initial_early/=0;clf%early_stopping=initial_early/=0
    reg%random_state=initial_seed;clf%random_state=initial_seed
    reg%validation_fraction=initial_validation;clf%validation_fraction=initial_validation
    reg%validation_count=initial_count;clf%validation_count=initial_count
    reg%max_features=initial_fraction;clf%max_features=initial_fraction
    reg%scoring=initial_scoring;clf%scoring=initial_scoring
    reg%early_stopping_mode=initial_mode;clf%early_stopping_mode=initial_mode
    original_x=x
    if(level_change>0) then
      do j=1,p
        if(cat_mask(j)==0) cycle
        if(level_change==1) then
          highest=maxval(x(:,j),mask=.not.ieee_is_nan(x(:,j)))
          lowest=minval(x(:,j),mask=.not.ieee_is_nan(x(:,j)))
          do node=1,n
            if(ieee_is_nan(x(node,j))) cycle
            if(x(node,j)==highest) x(node,j)=lowest
          end do
        else
          x(:20,j)=999
        end if
      end do
    end if
    call fit()
    x=original_x
    reg%scoring=scoring;clf%scoring=scoring
    reg%early_stopping_mode=early_mode;clf%early_stopping_mode=early_mode
    reg%early_stopping=early/=0;clf%early_stopping=early/=0
    reg%random_state=seed;clf%random_state=seed
    reg%validation_fraction=validation_fraction;clf%validation_fraction=validation_fraction
    reg%validation_count=validation_count;clf%validation_count=validation_count
    reg%max_features=fraction;clf%max_features=fraction
    if(changed/=0) then
      reg%interaction_cst='no_interactions';clf%interaction_cst='no_interactions'
    end if
    reg%warm_start=.true.;clf%warm_start=.true.;reg%max_iter=iterations;clf%max_iter=iterations
  end if
  call fit()
  if(kind==0) then
    print *,reg%n_iter_,reg%n_trees_per_iteration_,reg%n_features_in_
    print '( *(es25.16e3,1x))',reg%baseline_prediction_
    raw=reg%raw_predict(x);query=reg%raw_predict(q);staged=reg%staged_raw_predict(q)
    print '( *(es25.16e3,1x))',raw
    print '( *(es25.16e3,1x))',query
    print '( *(es25.16e3,1x))',staged
    print '( *(es25.16e3,1x))',reg%predict(q)
    print *
    print '( *(es25.16e3,1x))',reg%train_score_
    print *
    print *,reg%bin_mapper_%n_bins_non_missing_
    do j=1,p
      print '( *(es25.16e3,1x))',reg%bin_mapper_%bin_thresholds_(j)%values
    end do
    do k=1,reg%n_trees_per_iteration_
      print *,[(size(reg%predictors_(j,k)%nodes_),j=1,reg%n_iter_)]
    end do
  else
    print *,clf%n_iter_,clf%n_trees_per_iteration_,clf%n_features_in_
    print '( *(es25.16e3,1x))',clf%baseline_prediction_
    raw=clf%raw_predict(x);query=clf%raw_predict(q);staged=clf%staged_raw_predict(q)
    print '( *(es25.16e3,1x))',raw
    print '( *(es25.16e3,1x))',query
    print '( *(es25.16e3,1x))',staged
    print *,clf%predict(q)
    proba=clf%predict_proba(q);print '( *(es25.16e3,1x))',proba
    print '( *(es25.16e3,1x))',clf%train_score_
    print *,clf%classes_
    print *,clf%bin_mapper_%n_bins_non_missing_
    do j=1,p
      print '( *(es25.16e3,1x))',clf%bin_mapper_%bin_thresholds_(j)%values
    end do
    do k=1,clf%n_trees_per_iteration_
      print *,[(size(clf%predictors_(j,k)%nodes_),j=1,clf%n_iter_)]
    end do
  end if
  if(kind==0) then
    print '( *(es25.16e3,1x))',reg%validation_score_
    do k=1,reg%n_trees_per_iteration_
      do j=1,reg%n_iter_
        print *,reg%predictors_(j,k)%nodes_%feature
        print *,reg%predictors_(j,k)%nodes_%left
        print *,reg%predictors_(j,k)%nodes_%right
      end do
    end do
  else
    print '( *(es25.16e3,1x))',clf%validation_score_
    do k=1,clf%n_trees_per_iteration_
      do j=1,clf%n_iter_
        print *,clf%predictors_(j,k)%nodes_%feature
        print *,clf%predictors_(j,k)%nodes_%left
        print *,clf%predictors_(j,k)%nodes_%right
      end do
    end do
  end if
  if(kind==0) then
    print *,merge(1,0,reg%do_early_stopping_)
  else
    print *,merge(1,0,clf%do_early_stopping_)
  end if
  if(kind==0) then
    print *,merge(1,0,reg%is_categorical_)
    do k=1,reg%n_trees_per_iteration_
      do j=1,reg%n_iter_
        call categorical_nodes(reg%predictors_(j,k))
      end do
    end do
  else
    print *,merge(1,0,clf%is_categorical_)
    do k=1,clf%n_trees_per_iteration_
      do j=1,clf%n_iter_
        call categorical_nodes(clf%predictors_(j,k))
      end do
    end do
  end if
  nf=1
  do j=1,p
    if(cat_mask(j)/=0) then
      nf=j;exit
    end if
  end do
  if(weighted==0) then
    if(kind==0) then
      recursive=reg%compute_partial_dependence_recursion(q(:,[nf]),[nf])
    else
      recursive=clf%compute_partial_dependence_recursion(q(:,[nf]),[nf])
    end if
    print '( *(es25.16e3,1x))',recursive
  else
    print *
  end if
contains
  subroutine categorical_nodes(tree)
    use sklearn_histogram_tree, only: histogram_tree,histogram_category_contains
    type(histogram_tree), intent(in) :: tree
    integer :: node,bit
    print *,merge(1,0,tree%nodes_%is_categorical)
    print *,tree%nodes_%bin_threshold
    print '( *(es25.16e3,1x))',tree%nodes_%threshold
    print *,tree%nodes_%count
    print *,tree%nodes_%depth
    print '( *(es25.16e3,1x))',tree%nodes_%value
    print '( *(es25.16e3,1x))',tree%nodes_%gain
    do node=1,size(tree%nodes_)
      if(.not.tree%nodes_(node)%is_categorical) cycle
      print *,[(merge(1,0,histogram_category_contains(tree%nodes_(node)%left_cat_bits,bit)),bit=0,255)]
      print *,[(merge(1,0,histogram_category_contains(tree%nodes_(node)%raw_cat_bits,bit)),bit=0,255)]
    end do
  end subroutine
  subroutine fit()
    if(kind==0) then
      if(weighted/=0) then
        call reg%fit(x,y,w)
      else
        call reg%fit(x,y)
      end if
    else
      if(weighted/=0) then
        call clf%fit(x,labels,w)
      else
        call clf%fit(x,labels)
      end if
    end if
  end subroutine
end program
