program hist_categorical_invalid_driver
  use sklearn_common, only: dp
  use sklearn_hist_gradient_boosting
  use sklearn_histogram_binning
  use sklearn_histogram_tree
  use, intrinsic :: iso_fortran_env, only: int16,int64,real32
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(hist_gradient_boosting_regressor) :: reg
  type(histogram_bin_mapper) :: mapper
  type(histogram_tree) :: tree
  real(dp) :: x(120,2),y(120),inf,nan
  real(dp), allocatable :: result(:)
  integer(int16), allocatable :: bins(:,:)
  integer :: i
  character(48) :: name
  call get_command_argument(1,name)
  inf=ieee_value(0._dp,ieee_positive_inf);nan=ieee_value(0._dp,ieee_quiet_nan)
  x(:,1)=real([(mod(i,4),i=1,120)],dp);x(:,2)=0;y=x(:,1)
  reg%categorical_features=[.true.,.false.];reg%max_iter=1
  select case(trim(name))
  case('mask');reg%categorical_features=[.true.]
  case('index')
    deallocate(reg%categorical_features);reg%categorical_indices=[0]
  case('both');reg%categorical_indices=[1]
  case('cardinality');reg%max_bins=3
  case('monotonic');reg%monotonic_cst=[1,0]
  case('fit_inf');x(1,1)=inf
  case('predict_inf')
    call reg%fit(x,y);x(1,1)=inf;result=reg%predict(x)
    error stop 'invalid prediction returned'
  case default
    mapper%max_bins=3;mapper%is_categorical=[.true.,.false.]
    allocate(mapper%known_categories(2));mapper%known_categories(1)%values=[0._dp,1._dp,2._dp]
    select case(trim(name))
    case('mapper_mask');mapper%is_categorical=[.true.]
    case('mapper_missing');deallocate(mapper%known_categories)
    case('mapper_numeric');mapper%known_categories(2)%values=[0._dp]
    case('mapper_nan');mapper%known_categories(1)%values=[nan]
    case('mapper_inf');mapper%known_categories(1)%values=[inf]
    case('mapper_range');mapper%known_categories(1)%values=[1000._dp]
    case('mapper_fraction');mapper%known_categories(1)%values=[.5_dp]
    case('mapper_order');mapper%known_categories(1)%values=[0._dp,2._dp,1._dp]
    case('mapper_cardinality');mapper%known_categories(1)%values=[0._dp,1._dp,2._dp,3._dp]
    case('tree_monotonic')
      call mapper%fit(x,0_int64);bins=mapper%transform(x)
      tree=grow_histogram_tree(bins,real(y,real32),spread(1._real32,1,120),mapper,1,3,2,0._dp,1._dp,[1,0])
      error stop 'invalid tree returned'
    end select
    call mapper%fit(x,0_int64)
    error stop 'invalid mapper returned'
  end select
  call reg%fit(x,y)
  error stop 'invalid case unexpectedly returned'
end program
