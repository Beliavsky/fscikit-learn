program test_forest_monotonic
  use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor,random_forest_classifier,extra_trees_classifier
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  implicit none
  class(random_forest_regressor),allocatable::reg
  class(random_forest_classifier),allocatable::clf
  type(csr_matrix)::path
  real(dp)::x(81,2),y(81),w(81),query(81,2),nan
  real(dp),allocatable::pred(:),before(:),prob(:,:)
  integer,allocatable::leaves(:,:),prior_leaves(:,:)
  integer::labels(81),i,j,k,kind,criterion,budget
  character(24)::mode
  character(16),parameter::criteria(4)=[character(16)::'squared_error','friedman_mse','absolute_error','poisson']
  call get_command_argument(1,mode);nan=ieee_value(0._dp,ieee_quiet_nan)
  do j=1,9
    do i=1,9
      k=(j-1)*9+i;x(k,:)=[real(i-5,dp)/4,real(j-5,dp)/4]
      y(k)=exp(.5_dp*(sin(4*x(k,1))-cos(5*x(k,2))+x(k,1)-x(k,2)))
      labels(k)=merge(9,-3,y(k)>1);w(k)=1+real(mod(k,4),dp)/4
    end do
  end do
  query=x
  if(len_trim(mode)>0)then
    allocate(random_forest_regressor::reg);reg%n_estimators=3;reg%monotonic_cst=[1,-1]
    select case(mode)
    case('length');reg%monotonic_cst=[1]
    case('empty');reg%monotonic_cst=[integer::]
    case('values');reg%monotonic_cst=[2,-1]
    case('int_min');reg%monotonic_cst=[-huge(1)-1,0]
    case('multi_reg');call reg%fit(x,spread(y,2,2))
    case('multi_class')
      allocate(random_forest_classifier::clf);clf%n_estimators=3;clf%monotonic_cst=[1,-1]
      call clf%fit(x,spread(labels,2,2))
    case('multiclass')
      allocate(random_forest_classifier::clf);clf%n_estimators=3;clf%monotonic_cst=[1,-1]
      call clf%fit(x,[(mod(i,3),i=1,81)])
    case('first_cst')
      call reg%fit(x,y);reg%warm_start=.true.;reg%n_estimators=5;deallocate(reg%monotonic_cst)
    case('first_mae')
      deallocate(reg%monotonic_cst);reg%criterion='absolute_error';call reg%fit(x,y)
      reg%warm_start=.true.;reg%n_estimators=5;reg%criterion='squared_error'
    case('grow_bad')
      deallocate(reg%monotonic_cst);call reg%fit(x,y);reg%warm_start=.true.;reg%n_estimators=5
      reg%monotonic_cst=[2]
    case('zero_query');reg%monotonic_cst=[0,0]
    end select
    call reg%fit(x,y,w);query(1,1)=nan
    if(mode=='nanpath')then
      path=reg%decision_path(query)
    else if(mode=='nanapply')then
      leaves=reg%apply(query)
    else
      pred=reg%predict(query)
    end if
    error stop 'forest monotonic guard unexpectedly returned'
  end if
  do kind=0,1
    do criterion=1,4
      do budget=0,1
        if(kind==0)then
          allocate(random_forest_regressor::reg)
        else
          allocate(extra_trees_regressor::reg)
        end if
        reg%monotonic_cst=[1,-1];reg%criterion=criteria(criterion);reg%n_estimators=5;reg%random_state=7
        reg%max_depth=6;reg%max_leaf_nodes=6*budget;reg%oob_score=.true.;call reg%set_bootstrap(.true.)
        call reg%fit(x,y,w);pred=reg%predict(query);call ordered(pred,'forest regression monotonic coordinate grid')
        call require(allocated(reg%oob_counts_),'constrained forest computes OOB state')
        do i=1,5
          call require(all(reg%estimators_(i)%monotonic_cst==[1,-1]),'regression component owns constraints')
        end do
        deallocate(reg)
      end do
    end do
    if(kind==0)then
      allocate(random_forest_classifier::clf)
    else
      allocate(extra_trees_classifier::clf)
    end if
    clf%monotonic_cst=[1,-1];clf%n_estimators=5;clf%max_features=2;clf%random_state=42
    call clf%set_bootstrap(.true.);clf%oob_score=.true.;call clf%fit(x,labels,w)
    prob=clf%predict_proba(query);call ordered(prob(:,2),'forest positive-class monotonic coordinate grid')
    call require(all(abs(sum(prob,dim=2)-1)<1.e-13_dp),'constrained forest probabilities normalize')
    x(1,1)=nan;call clf%fit(x,labels,w);prob=clf%predict_proba(query)
    call require(all(ieee_is_finite(prob)),'constrained forest accepts NaN training and OOB queries')
    x=query;deallocate(clf)
  end do
  allocate(random_forest_regressor::reg);reg%monotonic_cst=[1,-1];reg%n_estimators=3
  call reg%fit(x,y,w);prior_leaves=reg%apply(query)
  reg%warm_start=.true.;reg%n_estimators=5;reg%monotonic_cst=[-1,1];call reg%fit(x,y,w)
  leaves=reg%apply(query);call require(all(leaves(:,:3)==prior_leaves),'warm forest preserves fitted prefix')
  call require(all(reg%estimators_(1)%monotonic_cst==[1,-1]),'warm prefix retains old directions')
  call require(all(reg%estimators_(4)%monotonic_cst==[-1,1]),'warm growth uses new directions')
  before=reg%predict(query);reg%monotonic_cst=[2];x(1,1)=nan;call reg%fit(x,y,w)
  pred=reg%predict(query);call require(all(pred==before),'no-growth invalid controls do not alter old trees')
  deallocate(reg);x=query
  allocate(random_forest_regressor::reg);reg%n_estimators=2;call reg%fit(x,y,w)
  reg%warm_start=.true.;reg%n_estimators=4;reg%monotonic_cst=[1,-1];x(1,1)=nan
  call reg%fit(x,y,w);query(1,1)=nan;pred=reg%predict(query)
  call require(all(ieee_is_finite(pred)),'first unconstrained component permits NaN queries across mixed prefix')
  path=reg%decision_path(query);leaves=reg%apply(query)
  call require(size(leaves,2)==4.and.path%n_rows==81,'mixed constraint path and apply validation')
  print *,'Monotonic forests, NaN masks, OOB and warm prefixes: PASS'
contains
  subroutine ordered(a,message)
    real(dp),intent(in)::a(:)
    character(*),intent(in)::message
    integer::i,j,k
    do j=1,9
      do i=1,9
        k=(j-1)*9+i
        if(i<9)call require(a(k+1)>=a(k)-1.e-13_dp,message)
        if(j<9)call require(a(k+9)<=a(k)+1.e-13_dp,message)
      end do
    end do
  end subroutine
end program
