program test_tree_monotonic
  use sklearn_tree,only:decision_tree_regressor,decision_tree_classifier,extra_tree_regressor,extra_tree_classifier
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  class(decision_tree_regressor),allocatable::reg
  class(decision_tree_classifier),allocatable::clf
  type(csr_matrix)::path
  real(dp)::x(81,2),y(81),w(81),q(81,2),nan
  real(dp),allocatable::pred(:),prob(:,:)
  integer::labels(81),i,j,k,t,criterion,budget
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
  q=x
  if(len_trim(mode)>0)then
    allocate(decision_tree_regressor::reg);reg%monotonic_cst=[1,-1]
    select case(mode)
    case('length');reg%monotonic_cst=[1]
    case('empty');reg%monotonic_cst=[integer::]
    case('values');reg%monotonic_cst=[2,-1]
    case('int_min');reg%monotonic_cst=[-huge(1)-1,0]
    case('multi_reg');call reg%fit(x,spread(y,2,2))
    case('zero_multi');reg%monotonic_cst=[0,0];call reg%fit(x,spread(y,2,2))
    case('multi_class')
      allocate(decision_tree_classifier::clf);clf%monotonic_cst=[1,-1]
      call clf%fit(x,spread(labels,2,2))
    case('multiclass')
      allocate(decision_tree_classifier::clf);clf%monotonic_cst=[1,-1]
      call clf%fit(x,[(mod(i,3),i=1,81)])
    case('nanfit');x(1,1)=nan
    case('zero_nan');reg%monotonic_cst=[0,0];x(1,1)=nan
    case('zero_weight_nan');x(1,1)=nan;w(1)=0
    end select
    call reg%fit(x,y,w)
    if(mode=='nanquery'.or.mode=='zero_nan_query')then
      if(mode=='zero_nan_query')reg%monotonic_cst=[0,0]
      q(1,1)=nan;pred=reg%predict(q)
    else if(mode=='nanpath')then
      q(1,1)=nan;path=reg%decision_path(q)
    end if
    error stop 'monotonic guard unexpectedly returned'
  end if
  do t=0,2
    do criterion=1,4
      do budget=0,1
        if(t==2)then
          allocate(extra_tree_regressor::reg)
        else
          allocate(decision_tree_regressor::reg)
        end if
        reg%monotonic_cst=[1,-1];reg%random_thresholds=t==1;reg%random_state=42
        reg%criterion=criteria(criterion);reg%max_leaf_nodes=6*budget
        reg%max_depth=8;call reg%fit(x,y,w);pred=reg%predict(q)
        call increasing_grid(pred,'monotonic regression coordinate grid')
        call require(all(reg%monotonic_cst==[1,-1]),'fit preserves constraint directions')
        deallocate(reg)
      end do
    end do
    if(t==2)then
      allocate(extra_tree_classifier::clf)
    else
      allocate(decision_tree_classifier::clf)
    end if
    clf%monotonic_cst=[1,-1];clf%random_thresholds=t==1;clf%random_state=7
    clf%max_features=2;clf%max_depth=7;call clf%fit(x,labels,w);prob=clf%predict_proba(q)
    call increasing_grid(prob(:,2),'monotonic positive-class probabilities')
    call require(all(prob>=0).and.all(prob<=1),'constrained probabilities are bounded')
    call require(all(abs(sum(prob,dim=2)-1)<1.e-14_dp),'constrained binary probabilities sum to one')
    deallocate(clf)
  end do
  allocate(decision_tree_classifier::clf);clf%monotonic_cst=[1,-1]
  call clf%fit(x,spread(7,1,81),w);prob=clf%predict_proba(q)
  call require(all(shape(prob)==[81,1]).and.all(prob==1),'constrained single-class tree has one owned probability')
  print *,'Monotonic CART and ExtraTree constraints: PASS'
contains
  subroutine increasing_grid(values,message)
    real(dp),intent(in)::values(:)
    character(*),intent(in)::message
    integer::i,j,k
    do j=1,9
      do i=1,9
        k=(j-1)*9+i
        if(i<9)call require(values(k+1)>=values(k)-1.e-13_dp,message)
        if(j<9)call require(values(k+9)<=values(k)+1.e-13_dp,message)
      end do
    end do
  end subroutine
end program
