program test_truncated_search
  use sklearn,only:dp,truncated_svd,param,parameter_set
  use sklearn_common,only:require
  use sklearn_search_adapters,only:reset_search_clone,set_search_params
  implicit none
  type(truncated_svd)::model
  type(parameter_set)::parameters
  real(dp)::x(32,5)
  integer::i,j
  do j=1,5
    do i=1,32
      x(i,j)=sin(.13_dp*i*j)+.01_dp*i*j
    end do
  end do
  model%algorithm='arpack';model%n_components=2;model%tol=.001_dp;model%random_state=7
  call model%fit(x);call reset_search_clone(model)
  call require(.not.allocated(model%components_).and..not.allocated(model%singular_values_), &
    'TruncatedSVD clone drops fitted arrays')
  call require(model%n_components_==0.and.model%n_features_in_==0,'TruncatedSVD clone clears fitted dimensions')
  call require(model%algorithm=='arpack'.and.model%tol==.001_dp.and.model%random_state==7, &
    'TruncatedSVD clone retains constructor settings')
  allocate(parameters%items(2));parameters%items(1)%name='algorithm';parameters%items(1)%value=param('randomized')
  parameters%items(2)%name='n_components';parameters%items(2)%value=param(3)
  call set_search_params(model,parameters)
  call require(model%algorithm=='randomized'.and.model%n_components==3,'TruncatedSVD nested search parameters')
  parameters%items(1)%name='tol';parameters%items(1)%value=param(.01_dp)
  parameters%items(2)%name='n_iter';parameters%items(2)%value=param(7)
  call set_search_params(model,parameters)
  call require(model%tol==.01_dp.and.model%n_iter==7,'TruncatedSVD tolerance/iteration search controls')
  print *,'TruncatedSVD constructor clones and search parameters: PASS'
end program
