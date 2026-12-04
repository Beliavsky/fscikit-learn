program test_pca_search
  use sklearn,only:dp,pca,param,parameter_set
  use sklearn_common,only:require
  use sklearn_search_adapters,only:reset_search_clone,set_search_params
  implicit none
  type(pca)::model
  type(parameter_set)::parameters
  real(dp)::x(32,4)
  integer::i,j
  do j=1,4
    do i=1,32
      x(i,j)=sin(.13_dp*i*j)+.03_dp*i
    end do
  end do
  model%n_components=2;model%svd_solver='arpack';model%tol=1.e-10_dp;model%random_state=7
  call model%fit(x);call reset_search_clone(model)
  call require(.not.allocated(model%components_).and..not.allocated(model%mean_),'PCA search clone drops arrays')
  call require(model%n_samples_==0.and.model%n_features_in_==0.and.model%n_components_==0,'PCA clone drops fitted dimensions')
  call require(model%tol==1.e-10_dp.and.model%svd_solver=='arpack'.and.model%random_state==7, &
    'PCA clone retains solver constructor settings')
  allocate(parameters%items(1));parameters%items(1)%name='n_components'
  parameters%items(1)%value=param();call set_search_params(model,parameters)
  call require(model%dimension_mode=='count'.and.model%n_components==0,'PCA parameter None selects default count')
  parameters%items(1)%value=param(0);call set_search_params(model,parameters)
  call require(model%dimension_mode=='zero','PCA explicit integer zero differs from None')
  parameters%items(1)%value=param(.8_dp);call set_search_params(model,parameters)
  call require(model%dimension_mode=='variance'.and.model%variance_fraction==.8_dp,'PCA fractional parameter')
  parameters%items(1)%value=param('mle');call set_search_params(model,parameters)
  call require(model%dimension_mode=='mle','PCA MLE parameter')
  parameters%items(1)%name='iterated_power';parameters%items(1)%value=param('auto')
  call set_search_params(model,parameters);call require(model%iterated_power==-1,'PCA automatic iteration parameter')
  parameters%items(1)%name='tol';parameters%items(1)%value=param(.0001_dp)
  call set_search_params(model,parameters);call require(model%tol==.0001_dp,'PCA search tolerance parameter')
  print *,'PCA search parameters and constructor-only clones: PASS'
end program
