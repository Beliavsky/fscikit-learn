program test_lle_neighbors
 use sklearn_common,only:dp,require
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_neighbors,only:nearest_neighbors,lle_neighbor_input
 use sklearn_feature_composition,only:clone_model
 use sklearn_pipeline,only:pipeline
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 use, intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(locally_linear_embedding)::model
 type(nearest_neighbors)::nn
 type(pipeline)::pipe
 type(parameter_set)::settings
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(36,3),q(5,3),training(64,3)
 real(dp),allocatable::large_query(:,:)
 real(dp),allocatable::z(:,:),expected(:,:),features(:,:),dist(:,:)
 integer,allocatable::ids(:,:),neighbors(:,:)
 integer::i,k
 character(32)::guard
 character(16),parameter::algorithms(4)=[character(16)::'auto','brute','kd_tree','ball_tree']
 call get_command_argument(1,guard)
 if(guard=='memory')then
  do i=1,64;training(i,:)=[.13_dp*i,sin(.31_dp*i),cos(.17_dp*i)];end do
  model%n_neighbors=8;model%eigen_solver='dense';call model%fit(training)
  allocate(large_query(200000,3))
  do i=1,200000;large_query(i,:)=training(1+mod(i-1,64),:)+.003_dp;end do
  z=model%transform(large_query)
  call require(all(shape(z)==[200000,2]).and.all(ieee_is_finite(z)),'large LLE query shape and finite output')
  print *,'LLE queries without full query distance table'
  stop
 end if
 do i=1,36;x(i,:)=[.13_dp*i,sin(.31_dp*i),cos(.17_dp*i)];end do;q=x(2:6,:)+.003_dp
 model%n_neighbors=8;model%eigen_solver='dense'
 if(guard=='algorithm')then;model%neighbors_algorithm='bad';call model%fit(x);error stop 'bad backend accepted';end if
 do k=1,4
  model%neighbors_algorithm=algorithms(k);z=model%fit_transform(x)
  nn%algorithm=algorithms(k);nn%n_neighbors=8;call nn%fit(x)
  call lle_neighbor_input(nn,8,features,ids,.false.)
  call require(all(model%neighbors_==ids),'LLE uses Source explicit training query and first-neighbor drop')
  call require(model%neighbors_method_==nn%fit_method_,'LLE fitted backend')
  expected=model%transform(q);model%neighbors_algorithm='bad';z=model%transform(q)
  call require(maxval(abs(z-expected))<1.e-12_dp,'query uses fitted backend after constructor mutation')
 end do
 if(guard=='query_k')then;model%n_neighbors=37;z=model%transform(q);error stop 'bad query k accepted';end if
 if(guard=='query_components')then;model%n_components=3;z=model%transform(q);error stop 'bad output dimension accepted';end if
 model%n_neighbors=4;z=model%transform(q);call require(all(shape(z)==[5,2]),'query uses current constructor neighbor count')
 model%neighbors_algorithm='ball_tree';call clone_model(model,copy)
 select type(copy)
 type is(locally_linear_embedding)
  call require(copy%neighbors_algorithm=='ball_tree'.and.copy%neighbors_method_=='auto'.and..not.allocated(copy%embedding_),'backend clone retains constructor and clears fit')
 end select
 model%n_neighbors=8;model%n_components=1;call model%fit(x);model%n_components=3;z=model%transform(q)
 call require(all(shape(z)==[5,3]).and.all(z(:,1)==z(:,3)),'Source one-column query broadcasting')
 model%n_components=2;model%neighbors_algorithm='auto'
 allocate(settings%items(1));settings%items(1)%name='neighbors_algorithm';settings%items(1)%value=param('brute')
 call set_search_params(model,settings)
 allocate(pipe%steps(1));pipe%steps(1)%name='map';allocate(pipe%steps(1)%model,source=model)
 call pipe%fit(x);z=pipe%transform(q)
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__neighbors_algorithm';search%param_grid(1)%axes(1)%values=[param('brute'),param('kd_tree'),param('ball_tree')]
 search%cv=3;search%scorer_func=>score;call search%fit(x);z=search%transform(q)
 call require(all(shape(z)==[5,2]),'typed LLE backend search')
 print *,'LLE neighbor backends, Source training indices, fitted queries, live k, clones and searches PASS'
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-1
 end function
end program
