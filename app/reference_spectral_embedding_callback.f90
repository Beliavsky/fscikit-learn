program reference_spectral_embedding_callback
 use sklearn_common,only:dp
 use sklearn_spectral,only:spectral_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_from_dense
 use sklearn_kernel_dispatch,only:pairwise_kernels
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:param,affinity_param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(spectral_embedding)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 type(parameter_set)::settings
 type(composition_matrix)::mapped
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:),z(:,:)
 integer::n,p,family,storage,aff,solver,components,i,ios
 character(:),allocatable::prefix
 allocate(settings%items(1));settings%items(1)%name='affinity'
 do
  read(*,*,iostat=ios)n,p,family,storage,aff,solver,components
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  model=empty;model%n_components=components;model%random_state=42;model%gamma=.4_dp
  model%eigen_tol=1.e-10_dp;model%eigen_solver='arpack';if(solver==1)model%eigen_solver='lobpcg'
  select case(aff)
  case(0);settings%items(1)%value=affinity_param(dense_graph)
  case(1);settings%items(1)%value=affinity_param(sparse_graph)
  case(2);settings%items(1)%value=affinity_param(asymmetric_graph)
  case(3);settings%items(1)%value=affinity_param(chain_graph)
  case(4);settings%items(1)%value=affinity_param(small_dense)
  case(5);settings%items(1)%value=affinity_param(small_sparse)
  case(6);settings%items(1)%value=param('precomputed')
  case(7);settings%items(1)%value=param('rbf')
  end select
  call set_search_params(model,settings)
  pipe=empty_pipe;inner=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='embedding'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='embedding';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else;allocate(pipe%steps(1)%model,source=model);end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='embedding__'
   end if
   search%cv=3;search%scorer_func=>score;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'affinity'
   if(aff==6)then
    search%param_grid(1)%axes(1)%values=[param('precomputed'),affinity_param(dense_graph)]
   else;search%param_grid(1)%axes(1)%values=[affinity_param(dense_graph),affinity_param(sparse_graph)];end if
   search%param_grid(1)%axes(2)%name=prefix//'n_components';search%param_grid(1)%axes(2)%values=[param(1),param(2)]
   call search%fit(x);call report(search%best_estimator_)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_;deallocate(search)
  else
   if(family==0)then
    if(storage==0)then;z=model%fit_transform(x);else;z=model%fit_transform(csr_from_dense(x));end if
    call report(model)
   else
    if(storage==0)then;z=pipe%fit_transform(x);else;mapped=pipe%fit_transform_mixed(csr_from_dense(x));z=mapped%to_dense();end if
    call report(pipe)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x)
 end do
contains
 function dense_graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  if(allocated(input%dense))then;output%dense=pairwise_kernels(input%dense,metric='rbf',gamma=.4_dp)
  else;output%dense=pairwise_kernels(input%sparse,metric='rbf',gamma=.4_dp);end if
 end function
 function sparse_graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output,temp
  temp=dense_graph(input);output%sparse=csr_from_dense(temp%dense)
 end function
 function asymmetric_graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  real(dp),allocatable::features(:,:)
  integer::j
  output=dense_graph(input);features=input%to_dense()
  do j=1,size(features,1);output%dense(j,:)=output%dense(j,:)+.01_dp*features(j,1);end do
 end function
 function chain_graph(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  real(dp),allocatable::a(:,:)
  integer::j
  allocate(a(input%n_rows(),input%n_rows()));a=0;do j=1,size(a,1);a(j,j)=1;if(j<size(a,1))then;a(j,j+1)=.8_dp;a(j+1,j)=.8_dp;end if;end do
  output%sparse=csr_from_dense(a)
 end function
 function small_dense(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output
  integer::j,k
  allocate(output%dense(5,5));do j=1,5;do k=1,5;output%dense(j,k)=exp(-.2_dp*real((j-k)**2,dp));end do;end do
 end function
 function small_sparse(input)result(output)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::output,temp
  temp=small_dense(input);output%sparse=csr_from_dense(temp%dense)
 end function
 recursive subroutine report(m)
  class(*),intent(in)::m
  select type(m)
  type is(spectral_embedding)
   write(*,'(*(i0,1x))')m%n_features_in_,size(m%embedding_,1),size(m%embedding_,2)
   write(*,'(*(es26.17e3,1x))')m%affinity_matrix_
   write(*,'(*(es26.17e3,1x))')m%embedding_
  type is(pipeline);call report(m%steps(size(m%steps))%model)
  end select
 end subroutine
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(spectral_embedding);v=-real(m%n_features_in_,dp)-.01_dp*m%n_components
  type is(pipeline);v=objective(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=objective(model)
 end function
end program
