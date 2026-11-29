program reference_hist_pdp_driver
  use sklearn_partial_dependence, only: partial_dependence,partial_dependence_result
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_common, only: dp
  implicit none
  type(hist_gradient_boosting_regressor) :: reg,reg_copy
  type(hist_gradient_boosting_classifier) :: clf,clf_copy
  type(partial_dependence_result) :: result
  real(dp), allocatable :: x(:,:),y(:),w(:),pw(:),grid(:,:),average(:,:)
  integer, allocatable :: labels(:),targets(:),categorical(:),mono(:)
  logical, allocatable :: categorical_mask(:)
  integer :: operation,kind,n,p,steps,seed,min_leaf,leaves,bins,weighted,balanced,early,refit
  integer :: ntarget,m,resolution,pd_weighted,ngroups,i,j,nf
  real(dp) :: rate,l2,fraction,validation,limits(2)
  character(24) :: loss,method,response,which
  read(*,*) operation,kind,n,p,steps,seed,min_leaf,leaves,bins,weighted,balanced,early,refit
  read(*,*) loss,rate,l2,fraction,validation
  allocate(x(n,p),y(n),w(n),pw(n),labels(n),categorical(p),mono(p))
  do i=1,n
    read(*,*) x(i,:)
  end do
  if(kind==0) then
    read(*,*) y
  else
    read(*,*) labels
  end if
  read(*,*) w;read(*,*) pw;read(*,*) mono
  call configure()
  read(*,*) ngroups
  if(ngroups>0) then
    allocate(reg%interaction_groups(ngroups),clf%interaction_groups(ngroups))
    do j=1,ngroups
      read(*,*) nf
      allocate(reg%interaction_groups(j)%features(nf))
      if(nf>0) read(*,*) reg%interaction_groups(j)%features
      clf%interaction_groups(j)=reg%interaction_groups(j)
    end do
  end if
  read(*,*) ntarget,m,resolution,pd_weighted
  read(*,*) method,response,which,limits
  allocate(targets(ntarget),grid(m,ntarget))
  if(ntarget>0) read(*,*) targets
  read(*,*) categorical
  categorical_mask=categorical/=0
  if(ntarget>0) then
    do i=1,m
      read(*,*) grid(i,:)
    end do
  end if
  call fit(weighted/=0.or.refit/=0)
  if(refit/=0) then
    if(refit==2) then
      reg=hist_gradient_boosting_regressor();clf=hist_gradient_boosting_classifier();call configure()
    else if(refit==3) then
      reg_copy=reg;reg=reg_copy;clf_copy=clf;clf=clf_copy
    end if
    call fit(.false.)
  end if
  if(operation==0) then
    if(kind==0) then
      average=reg%compute_partial_dependence_recursion(grid,targets)
    else
      average=clf%compute_partial_dependence_recursion(grid,targets)
    end if
    print *,shape(average)
    print '( *(es25.16e3,1x))',average
  else
    if(kind==0) then
      if(pd_weighted/=0) then
        result=partial_dependence(reg,x,targets,limits,resolution,categorical_mask,which,pw,method,response)
      else
        result=partial_dependence(reg,x,targets,limits,resolution,categorical_mask,which,method=method,response_method=response)
      end if
    else
      if(pd_weighted/=0) then
        result=partial_dependence(clf,x,targets,limits,resolution,categorical_mask,which,pw,method,response)
      else
        result=partial_dependence(clf,x,targets,limits,resolution,categorical_mask,which,method=method,response_method=response)
      end if
    end if
    print *,size(result%grid_values)
    do i=1,size(result%grid_values)
      print '( *(es25.16e3,1x))',result%grid_values(i)%values
    end do
    print *,merge(1,0,allocated(result%average)),merge(1,0,allocated(result%individual))
    if(allocated(result%average)) then
      print *,shape(result%average)
      print '( *(es25.16e3,1x))',result%average
    end if
    if(allocated(result%individual)) then
      print *,shape(result%individual)
      print '( *(es25.16e3,1x))',result%individual
    end if
  end if
contains
  subroutine configure()
    reg%max_iter=steps;clf%max_iter=steps;reg%random_state=seed;clf%random_state=seed
    reg%min_samples_leaf=min_leaf;clf%min_samples_leaf=min_leaf
    reg%max_leaf_nodes=leaves;clf%max_leaf_nodes=leaves
    reg%max_bins=bins;clf%max_bins=bins;reg%learning_rate=rate;clf%learning_rate=rate
    reg%l2_regularization=l2;clf%l2_regularization=l2;reg%max_features=fraction;clf%max_features=fraction
    reg%validation_fraction=validation;clf%validation_fraction=validation
    reg%early_stopping=early/=0;clf%early_stopping=early/=0
    reg%loss=loss;if(balanced/=0) clf%class_weight='balanced'
    if(any(mono/=0)) then
      reg%monotonic_cst=mono;clf%monotonic_cst=mono
    end if
  end subroutine
  subroutine fit(use_weights)
    logical, intent(in) :: use_weights
    if(kind==0) then
      if(use_weights) then
        call reg%fit(x,y,w)
      else
        call reg%fit(x,y)
      end if
    else
      if(use_weights) then
        call clf%fit(x,labels,w)
      else
        call clf%fit(x,labels)
      end if
    end if
  end subroutine
end program
