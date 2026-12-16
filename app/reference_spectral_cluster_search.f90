program reference_spectral_cluster_search
 use sklearn_common,only:dp
 use sklearn_cluster,only:spectral_clustering
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_from_dense
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(spectral_clustering)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 type(parameter_set)::settings
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:)
 integer,allocatable::labels(:)
 integer::n,p,family,storage,aff,solver,assignment,components,i,ios
 character(:),allocatable::prefix
 allocate(settings%items(1));settings%items(1)%name='affinity'
 do
  read(*,*,iostat=ios)n,p,family,storage,aff,solver,assignment,components
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  model=empty;model%n_clusters=3;model%n_init=3;model%n_neighbors=5;model%random_state=42
  model%gamma=.4_dp;model%n_components=components;model%eigen_tol=1.e-10_dp;model%eigen_solver='arpack'
  if(solver==1)model%eigen_solver='lobpcg'
  select case(assignment)
  case(0);model%assign_labels='cluster_qr'
  case(1);model%assign_labels='kmeans'
  case(2);model%assign_labels='discretize'
  end select
  select case(aff)
  case(0);settings%items(1)%value=param('rbf')
  case(1);settings%items(1)%value=param(kernel)
  case(2);settings%items(1)%value=param(asymmetric)
  case(3);settings%items(1)%value=param('precomputed')
  case(4);settings%items(1)%value=param('nearest_neighbors')
  case(5);settings%items(1)%value=param('precomputed_nearest_neighbors')
  end select
  call set_search_params(model,settings)
  pipe=empty_pipe;inner=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='spectral'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='spectral';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else
   allocate(pipe%steps(1)%model,source=model)
  end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='spectral__'
   end if
   search%cv=3;search%scorer_func=>score
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'affinity'
   if(aff==3.or.aff==5)then
    search%param_grid(1)%axes(1)%values=[settings%items(1)%value,param(kernel)]
   else
    search%param_grid(1)%axes(1)%values=[param(kernel),param('rbf')]
   end if
   search%param_grid(1)%axes(2)%name=prefix//'n_components';search%param_grid(1)%axes(2)%values=[param(),param(2)]
   call search%fit(x);call report(search%best_estimator_)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_
   deallocate(search)
  else
   if(family==0)then
    if(storage==0)then;labels=model%fit_predict(x);else;labels=model%fit_predict(csr_from_dense(x));end if
    call report(model)
   else
    if(storage==0)then;labels=pipe%fit_predict(x);else;labels=pipe%fit_predict(csr_from_dense(x));end if
    call report(pipe)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x)
 end do
contains
 real(dp)function kernel(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=exp(-.4_dp*sum((a-b)**2))
 end function
 real(dp)function asymmetric(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=exp(-.4_dp*sum((a-b)**2))+.01_dp*a(1)
 end function
 recursive subroutine report(m)
  class(*),intent(in)::m
  select type(m)
  type is(spectral_clustering)
   write(*,'(*(i0,1x))')m%labels_
   write(*,'(*(i0,1x))')m%n_features_in_,m%n_clusters,m%n_components
   write(*,'(*(es26.17e3,1x))')m%affinity_matrix_
   write(*,'(*(es26.17e3,1x))')matmul(m%embedding_,transpose(m%embedding_))
  type is(pipeline);call report(m%steps(size(m%steps))%model)
  end select
 end subroutine
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  integer::c
  v=-100
  select type(m)
  type is(spectral_clustering)
   c=m%n_components;if(c==0)c=m%n_clusters
   v=-real(m%n_features_in_,dp)-.01_dp*c
   if(associated(m%affinity_function))v=v-.25_dp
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
