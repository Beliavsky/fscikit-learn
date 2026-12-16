program reference_isomap_neighbors
 use sklearn_common,only:dp
 use sklearn_manifold,only:isomap
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_from_dense
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(isomap)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 type(parameter_set)::settings
 type(composition_matrix)::mapped
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 integer::n,p,m,family,storage,query,metric,mode,path,algorithm,i,ios
 character(:),allocatable::prefix
 allocate(settings%items(1));settings%items(1)%name='metric'
 do
  read(*,*,iostat=ios)n,p,m,family,storage,query,metric,mode,path,algorithm
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));do i=1,n;read(*,*)x(i,:);end do;do i=1,m;read(*,*)q(i,:);end do
  model=empty
  select case(algorithm)
  case(0);model%neighbors_algorithm='auto'
  case(1);model%neighbors_algorithm='brute'
  case(2);model%neighbors_algorithm='kd_tree'
  case(3);model%neighbors_algorithm='ball_tree'
  end select
  model%n_neighbors=4;model%eigen_solver='dense';model%path_method='FW'
  if(path==1)model%path_method='D'
  if(mode/=0)then;model%n_neighbors=0;model%radius=1._dp;if(mode==2)model%radius=.1_dp;end if
  select case(metric)
  case(0);settings%items(1)%value=param(euclidean)
  case(1);settings%items(1)%value=param(weighted)
  case(2);settings%items(1)%value=param(chebyshev)
  case(3);settings%items(1)%value=param('euclidean')
  case(4);settings%items(1)%value=param('manhattan')
  case(5);settings%items(1)%value=param('minkowski');model%p=3
  end select
  call set_search_params(model,settings)
  pipe=empty_pipe;inner=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='map'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='map';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else;allocate(pipe%steps(1)%model,source=model);end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='map__'
   end if
   search%cv=3;search%scorer_func=>score;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'neighbors_algorithm'
   if(metric<=2)then
    search%param_grid(1)%axes(1)%values=[param('brute'),param('ball_tree')]
   else
    search%param_grid(1)%axes(1)%values=[param('brute'),param('kd_tree'),param('ball_tree')]
   end if
   search%param_grid(1)%axes(2)%name=prefix//'n_components';search%param_grid(1)%axes(2)%values=[param(1),param(2)]
   call search%fit(x);z=search%transform(q);call report(search%best_estimator_,z)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_;deallocate(search)
  else
   if(family==0)then
    if(storage==0)then;call model%fit(x);else;call model%fit(csr_from_dense(x));end if
    if(query==0)then;z=model%transform(q);else;z=model%transform(csr_from_dense(q));end if
    call report(model,z)
   else
    if(storage==0)then;call pipe%fit(x);else;call pipe%fit(csr_from_dense(x));end if
    if(query==0)then;z=pipe%transform(q);else;mapped=pipe%transform_mixed(csr_from_dense(q));z=mapped%to_dense();end if
    call report(pipe,z)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x,q)
 end do
contains
 real(dp)function euclidean(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=sqrt(sum((a-b)**2))
 end function
 real(dp)function weighted(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  integer::j
  v=0;do j=1,size(a);v=v+real(mod(j-1,3)+1,dp)*abs(a(j)-b(j));end do
 end function
 real(dp)function chebyshev(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=maxval(abs(a-b))
 end function
 recursive subroutine report(m,z)
  class(*),intent(in)::m
  real(dp),intent(in)::z(:,:)
  real(dp),allocatable::g(:,:),means(:)
  integer::count
  select type(m)
  type is(isomap)
   i=0
   select case(m%neighbors_method_)
   case('brute');i=1
   case('kd_tree');i=2
   case('ball_tree');i=3
   end select
   write(*,'(*(i0,1x))')m%n_features_in_,m%n_features_out_,m%n_samples_fit_,i
   write(*,'(*(es26.17e3,1x))')m%dist_matrix_
   write(*,'(*(es26.17e3,1x))')m%embedding_
   write(*,'(*(es26.17e3,1x))')z
   write(*,'(es26.17e3)')m%reconstruction_error()
   count=size(m%dist_matrix_,1);g=-.5_dp*m%dist_matrix_**2;means=sum(g,dim=1)/count
   g=g-spread(means,1,count)-spread(means,2,count)+sum(means)/count
   write(*,'(*(es26.17e3,1x))')sum(g*g),sum(m%kernel_pca_%eigenvalues_**2)
   write(*,'(*(es26.17e3,1x))')m%kernel_pca_%eigenvalues_
  type is(pipeline);call report(m%steps(size(m%steps))%model,z)
  end select
 end subroutine
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(isomap);v=-real(m%n_components,dp)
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
