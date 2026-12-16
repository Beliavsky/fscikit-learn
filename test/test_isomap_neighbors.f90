program test_isomap_neighbors
 use sklearn_common,only:dp,require
 use sklearn_manifold,only:isomap
 use sklearn_sparse,only:csr_from_dense
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 implicit none
 type(isomap)::model,reference
 type(parameter_set)::settings
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(36,3),q(6,3)
 real(dp),allocatable::z(:,:),expected(:,:)
 integer::i,k
 character(32)::guard
 character(16),parameter::algorithms(4)=[character(16)::'brute','kd_tree','ball_tree','auto']
 call get_command_argument(1,guard)
 do i=1,36;x(i,:)=[.13_dp*i,sin(.31_dp*i),cos(.17_dp*i)];end do;q=x(2:7,:)+.003_dp
 model%n_neighbors=4;model%eigen_solver='dense';model%metric='euclidean'
 select case(guard)
 case('alias');model%metric='p';call model%fit(x);error stop 'invalid alias accepted'
 case('algorithm');model%neighbors_algorithm='bad';call model%fit(x);error stop 'algorithm accepted'
 case('callback_kd');model%metric_function=>metric;model%neighbors_algorithm='kd_tree';call model%fit(x);error stop 'callback KD accepted'
 case('precomputed_tree');model%metric='precomputed';model%neighbors_algorithm='ball_tree';call model%fit(x);error stop 'precomputed tree accepted'
 case('cosine_kd');model%metric='cosine';model%neighbors_algorithm='kd_tree';call model%fit(x);error stop 'cosine KD accepted'
 end select
 do k=1,4
  model%neighbors_algorithm=algorithms(k);call model%fit(x);z=model%transform(q)
  if(k==1)then;reference=model;expected=z
  else
   call require(maxval(abs(model%dist_matrix_-reference%dist_matrix_))<1.e-10_dp,'Isomap backend geodesics')
   call require(maxval(abs(z-expected))<1.e-8_dp,'Isomap backend projection')
  end if
  if(k<=3)call require(model%neighbors_method_==algorithms(k),'explicit backend fitted state')
 end do
 call require(model%neighbors_method_=='kd_tree','Isomap Source auto chooses KDTree')
 if(guard=='query'.or.guard=='changed_query')then
  if(guard=='changed_query')model%neighbors_algorithm='brute'
  z=model%transform(csr_from_dense(q));error stop 'tree CSR query accepted'
 end if
 model%neighbors_algorithm='ball_tree';call clone_model(model,copy)
 select type(copy)
 type is(isomap)
  call require(copy%neighbors_algorithm=='ball_tree'.and.copy%neighbors_method_=='auto'.and..not.allocated(copy%embedding_),'backend constructor clone clears fit')
 end select
 model%metric_function=>metric;model%neighbors_algorithm='ball_tree';call model%fit(x)
 call require(model%neighbors_method_=='ball_tree','callable BallTree backend')
 model%neighbors_algorithm='brute';call model%fit(x);z=model%transform(csr_from_dense(q))
 call require(all(shape(z)==[6,2]),'explicit callback brute permits CSR queries')
 nullify(model%metric_function);model%neighbors_algorithm='ball_tree';call model%fit(csr_from_dense(x))
 call require(model%neighbors_method_=='brute','sparse named tree request falls back to brute')
 z=model%transform(csr_from_dense(q));call require(all(shape(z)==[6,2]),'sparse fallback query')
 allocate(settings%items(1));settings%items(1)%name='neighbors_algorithm';settings%items(1)%value=param('brute')
 call set_search_params(model,settings)
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='neighbors_algorithm';search%param_grid(1)%axes(1)%values=[param('brute'),param('kd_tree'),param('ball_tree')]
 search%cv=3;search%scorer_func=>score;call search%fit(x);z=search%transform(q)
 call require(size(search%cv_results_%params)==3.and.all(shape(z)==[6,2]),'typed backend search')
 print *,'Isomap brute/KD/BallTree/auto, fitted backend snapshots, sparse fallback and search PASS'
contains
 real(dp)function metric(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=sum(abs(a-b))
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-1
 end function
end program
