program test_halving
  use sklearn_common,only:dp,require
  use sklearn_search
  use sklearn_linear_model,only:ridge
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(halving_grid_search_cv)::search,copied
  type(halving_random_search_cv)::random
  type(ridge)::base
  type(parameter_value)::value
  real(dp)::x(72,2),y(72)
  real(dp),allocatable::prediction(:)
  integer::i,last_start
  do i=1,72
    x(i,:)=[real(i,dp)/20,sin(real(i,dp))]
  end do
  y=1+2*x(:,1)-.5_dp*x(:,2)
  allocate(search%estimator,source=base)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='alpha'
  search%param_grid(1)%axes(1)%values=[(param(real(i,dp)),i=0,8)]
  search%factor=3;search%cv=3;search%min_resources=8;search%return_train_score=.true.
  search%scorer_func=>round_score
  call search%fit(x,y)
  call require(all(search%n_candidates_==[9,3,1]),'halving candidate schedule')
  call require(all(search%n_resources_==[8,24,72]),'halving resource schedule')
  call require(search%n_remaining_candidates_==1,'halving survivor count')
  last_start=1+sum(search%n_candidates_(:search%n_iterations_-1))
  call require(search%best_index_>=last_start,'best candidate must come from final iteration')
  call require(search%best_score_<maxval(search%cv_results_%mean_test_score(:,1)), &
    'final-iteration selection can differ from global score maximum')
  call require(allocated(search%cv_results_%split_train_score),'halving training results')
  call require(size(search%param_grid)==1.and.size(search%param_grid(1)%axes(1)%values)==9, &
    'fitting preserves constructor parameter grid')
  prediction=search%predict(x);call require(size(prediction)==72,'halving refit prediction')
  copied=search;search%refit=.false.;search%scorer_func=>nan_score
  call search%fit(x,y)
  last_start=1+sum(search%n_candidates_(:search%n_iterations_-1))
  call require(search%best_index_==last_start.and.ieee_is_nan(search%best_score_), &
    'all-NaN final scores choose first final candidate')
  call require(.not.allocated(search%best_estimator_),'refit false clears previous fitted estimator')
  prediction=copied%predict(x);call require(size(prediction)==72,'copied fitted halving model survives refit')
  random%grid_search_cv=copied%grid_search_cv;random%scorer_func=>round_score
  random%n_candidates=7;random%random_state=7;random%factor=2
  random%min_resources=12;random%max_resources=24;random%aggressive_elimination=.true.
  call random%fit(x,y)
  call require(all(random%n_candidates_==[7,4,2]),'random halving candidate schedule')
  call require(all(random%n_resources_==[12,12,24]),'aggressive repeated initial resources')
  call require(random%n_iterations_==3.and.random%n_remaining_candidates_==1,'aggressive elimination counts')
  ! Resource is inserted into each candidate and retained in best_params_;
  ! the user's original searched grid remains independent.
  search=halving_grid_search_cv();allocate(search%estimator,source=base)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='fit_intercept'
  search%param_grid(1)%axes(1)%values=[param(.true.),param(.false.)]
  search%resource='alpha';search%min_resources=1;search%max_resources=8;search%factor=2
  search%scoring='neg_mean_squared_error';call search%fit(x,y)
  value=search%best_params_%get('alpha')
  call require(value%as_integer()==2,'final resource parameter appears in best parameters')
  call require(search%param_grid(1)%axes(1)%name=='fit_intercept','resource does not mutate original grid')
  ! Empty parameter dictionaries are valid candidates, including parameter resources.
  deallocate(search%param_grid);allocate(search%param_grid(1))
  call search%fit(x,y)
  call require(size(search%cv_results_%params)==1,'empty-grid resource candidate')
  print *,'Successive halving: PASS'
contains
  real(dp) function round_score(model,x,yr,yi) result(score)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    score=-real(size(x,1),dp)
  end function
  real(dp) function nan_score(model,x,yr,yi) result(score)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    score=ieee_value(0._dp,ieee_quiet_nan)
  end function
end program
