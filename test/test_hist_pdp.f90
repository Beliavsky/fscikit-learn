program test_hist_pdp
  use sklearn, only: dp,partial_dependence,partial_dependence_result,dependence_recursion, &
    hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_histogram_tree, only: histogram_tree,histogram_node
  use sklearn_common, only: require
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(histogram_tree) :: tree
  type(hist_gradient_boosting_regressor) :: reg,weighted
  type(hist_gradient_boosting_classifier) :: clf
  type(partial_dependence_result) :: result,brute
  procedure(dependence_recursion), pointer :: callback
  real(dp) :: grid(4,1),output(4),x(40,2),y(40),w(40),nan
  real(dp), allocatable :: average(:,:),empty_grid(:,:)
  integer :: i,labels(40),predict_calls=0,recursion_calls=0
  nan=ieee_value(0._dp,ieee_quiet_nan)
  allocate(tree%nodes_(3))
  tree%nodes_(1)=histogram_node(feature=1,left=2,right=3,count=4,threshold=.5_dp,missing_go_to_left=.true.)
  tree%nodes_(2)=histogram_node(count=3,value=2._dp)
  tree%nodes_(3)=histogram_node(count=1,value=6._dp)
  grid(:,1)=[0._dp,1._dp,nan,2._dp];output=0
  call tree%compute_partial_dependence(grid,[1],output)
  call require(all(output==[2._dp,6._dp,6._dp,6._dp]),'recursive target NaNs follow numeric comparison to right')
  average=reshape(tree%predict(grid),[1,4])
  call require(average(1,3)==2,'prediction still uses learned missing direction')
  allocate(empty_grid(4,0));output=1
  call tree%compute_partial_dependence(empty_grid,[integer::],output)
  call require(all(output==4),'complementary splits average counts and accumulate into existing output')
  do i=1,40
    x(i,:)=[real(i,dp),sin(real(i,dp))]
  end do
  y=7;w=1;labels=7;reg%max_iter=3;reg%min_samples_leaf=2
  call reg%fit(x,y)
  average=reg%compute_partial_dependence_recursion(grid,[1])
  call require(all(average==0),'histogram recursion excludes intercept-only prediction')
  result=partial_dependence(reg,x,[1],grid_resolution=3)
  call require(all(result%average==0).and..not.allocated(result%individual),'auto average selects recursion')
  brute=partial_dependence(reg,x,[1],grid_resolution=3,kind='both')
  call require(all(brute%average==7).and.all(brute%individual==7),'individual curves select inverse-link brute prediction')
  weighted=reg;call weighted%fit(x,y,w)
  result=partial_dependence(weighted,x,[1],grid_resolution=3,method='brute')
  call require(all(result%average==7),'brute method supports explicit fit weights')
  result=partial_dependence(reg,x,[1],grid_resolution=3,sample_weight=w)
  call require(all(result%average==7),'inspection weights select brute method')
  clf%max_iter=2;clf%min_samples_leaf=2;call clf%fit(x,labels)
  result=partial_dependence(clf,x,[1],grid_resolution=3,method='brute',response_method='decision_function')
  call require(all(result%average>30),'one-class inspection decision response uses sklearn positive-label convention')
  result=partial_dependence(clf,x,[1],grid_resolution=3)
  call require(all(result%average==0),'one-class recursion uses tree margins')
  callback=>recurse
  result=partial_dependence(x,[1],predict,grid_resolution=3,recursion=callback)
  call require(predict_calls==0.and.recursion_calls==1,'callback recursion receives the whole Cartesian grid once')
  call require(all(result%average==42),'recursion callback result layout')
  print *, 'Histogram recursive partial dependence: PASS'
contains
  function predict(data) result(values)
    real(dp), intent(in) :: data(:,:)
    real(dp), allocatable :: values(:,:)
    predict_calls=predict_calls+1;allocate(values(size(data,1),1));values=0
  end function
  function recurse(data,target_features) result(values)
    real(dp), intent(in) :: data(:,:)
    integer, intent(in) :: target_features(:)
    real(dp), allocatable :: values(:,:)
    recursion_calls=recursion_calls+1
    call require(all(target_features==[1]),'callback receives one-based target indices')
    allocate(values(1,size(data,1)));values=42
  end function
end program
