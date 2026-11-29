program hist_pdp_invalid_driver
  use sklearn_partial_dependence, only: partial_dependence,partial_dependence_result
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_histogram_tree, only: histogram_tree,histogram_node
  use sklearn_common, only: dp,require
  implicit none
  type(hist_gradient_boosting_regressor) :: reg
  type(hist_gradient_boosting_classifier) :: clf
  type(histogram_tree) :: tree
  type(partial_dependence_result) :: result
  real(dp) :: x(12,2),y(12),w(12),grid(2,1),out(2)
  real(dp), allocatable :: average(:,:)
  integer :: i,labels(12)
  character(48) :: name
  call get_command_argument(1,name)
  do i=1,12
    x(i,:)=[real(i,dp),sin(real(i,dp))];y(i)=i;labels(i)=merge(-3,7,i<=6)
  end do
  w=1;grid=1;out=0;reg%max_iter=2;reg%min_samples_leaf=1;clf%max_iter=2;clf%min_samples_leaf=1
  select case(trim(name))
  case('unfitted_direct');average=reg%compute_partial_dependence_recursion(grid,[1]);stop
  case('unfitted_public');result=partial_dependence(reg,x,[1]);stop
  case('unfitted_tree');call tree%compute_partial_dependence(grid,[1],out);stop
  case('tree_width')
    allocate(tree%nodes_(1));call tree%compute_partial_dependence(grid,[1,2],out);stop
  case('tree_output')
    allocate(tree%nodes_(1));call tree%compute_partial_dependence(grid,[1],out(:1));stop
  case('tree_empty')
    allocate(tree%nodes_(0));call tree%compute_partial_dependence(grid,[1],out);stop
  case('tree_mass')
    allocate(tree%nodes_(3));tree%nodes_(1)=histogram_node(feature=2,left=2,right=3,count=0)
    tree%nodes_(2)%count=0;tree%nodes_(3)%count=0
    call tree%compute_partial_dependence(grid,[1],out);stop
  case('callback_missing')
    result=partial_dependence(x,[1],predict,method='recursion');stop
  case('callback_shape')
    result=partial_dependence(x,[1],predict,recursion=wrong_shape);stop
  end select
  call reg%fit(x,y);call clf%fit(x,labels)
  select case(trim(name))
  case('fit_weights');call reg%fit(x,y,w);average=reg%compute_partial_dependence_recursion(grid,[1])
  case('sticky_weights')
    call reg%fit(x,y,w);call reg%fit(x,y);result=partial_dependence(reg,x,[1])
  case('grid_width');average=reg%compute_partial_dependence_recursion(grid,[1,2])
  case('target_zero');average=reg%compute_partial_dependence_recursion(grid,[0])
  case('target_large');average=reg%compute_partial_dependence_recursion(grid,[3])
  case('method_bad');result=partial_dependence(reg,x,[1],method='bad')
  case('reg_response');result=partial_dependence(reg,x,[1],response_method='decision_function')
  case('class_response');result=partial_dependence(clf,x,[1],response_method='bad')
  case('recursion_proba');result=partial_dependence(clf,x,[1],response_method='predict_proba')
  case('recursion_individual');result=partial_dependence(reg,x,[1],method='recursion',kind='individual')
  case('recursion_weights');result=partial_dependence(reg,x,[1],method='recursion',sample_weight=w)
  case default;call require(.false.,'unknown histogram partial dependence input case')
  end select
contains
  function predict(data) result(values)
    real(dp), intent(in) :: data(:,:)
    real(dp), allocatable :: values(:,:)
    allocate(values(size(data,1),1));values=0
  end function
  function wrong_shape(data,target_features) result(values)
    real(dp), intent(in) :: data(:,:)
    integer, intent(in) :: target_features(:)
    real(dp), allocatable :: values(:,:)
    allocate(values(1,size(data,1)+1));values=0
  end function
end program
