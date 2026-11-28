program test_hist_interactions
  use sklearn, only: dp,hist_gradient_boosting_regressor,histogram_feature_group
  use sklearn_common, only: require
  use sklearn_histogram_tree, only: histogram_tree
  implicit none
  type(hist_gradient_boosting_regressor) :: reg,copy,warm
  real(dp) :: x(160,4),y(160)
  real(dp), allocatable :: before(:),after(:)
  integer :: i,j
  do i=1,160
    do j=1,4
      x(i,j)=sin(real(i*(2*j+1),dp))
    end do
    y(i)=x(i,1)*x(i,2)+x(i,2)*x(i,3)+x(i,4)
  end do
  reg%max_iter=5;reg%min_samples_leaf=3;reg%max_leaf_nodes=12
  reg%interaction_cst='no_interactions';call reg%fit(x,y)
  do i=1,reg%n_iter_
    call check_path(reg%predictors_(i,1),1,0,1)
  end do
  copy=reg;before=copy%predict(x)
  reg%interaction_cst='pairwise';call reg%fit(x,y)
  do i=1,reg%n_iter_
    call check_path(reg%predictors_(i,1),1,0,2)
  end do
  after=copy%predict(x);call require(all(before==after),'fitted copy survives changed constraints')
  allocate(reg%interaction_groups(2));reg%interaction_groups(1)%features=[1,2,2]
  reg%interaction_groups(2)%features=[2,3];call reg%fit(x,y)
  copy=reg;copy%interaction_groups(1)%features=[4]
  call require(all(reg%interaction_groups(1)%features==[1,2,2]),'constraint groups have independent ownership')
  warm=reg;warm%warm_start=.true.;warm%max_iter=7
  deallocate(warm%interaction_groups);warm%interaction_cst='no_interactions';call warm%fit(x,y)
  do i=1,5
    call require(all(warm%predictors_(i,1)%nodes_%feature==reg%predictors_(i,1)%nodes_%feature), &
      'warm start retains old tree structure')
    call require(all(warm%predictors_(i,1)%nodes_%value==reg%predictors_(i,1)%nodes_%value), &
      'warm start retains old tree values')
  end do
  do i=6,7
    call check_path(warm%predictors_(i,1),1,0,1)
  end do
  deallocate(reg%interaction_groups);allocate(reg%interaction_groups(1))
  call reg%fit(x,y)
  reg%interaction_cst='pairwise';deallocate(reg%interaction_groups)
  call reg%fit(x(:,:1),y)
  print *, 'Histogram interaction constraints: PASS'
contains
  recursive subroutine check_path(tree,node,mask,limit)
    type(histogram_tree), intent(in) :: tree
    integer, intent(in) :: node,mask,limit
    integer :: next
    if(tree%nodes_(node)%left==0) return
    next=ibset(mask,tree%nodes_(node)%feature-1)
    call require(popcnt(next)<=limit,'path obeys interaction order')
    call check_path(tree,tree%nodes_(node)%left,next,limit)
    call check_path(tree,tree%nodes_(node)%right,next,limit)
  end subroutine
end program
