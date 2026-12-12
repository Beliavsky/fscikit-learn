program reference_spectral_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_model_distances,only:pairwise_distances
 implicit none
 type(spectral_embedding)::base
 type(pipeline)::graph,outer
 type(standard_scaler)::scaler
 type(grid_search_cv)::search
 type(composition_matrix)::mapped
 type(csr_matrix)::sparse
 real(dp)::x(18,3),y(18)
 real(dp),allocatable::z(:,:),data(:,:)
 integer::i,j,kind,storage,affinity,solver,seed,unit
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,storage,affinity,solver,seed;close(unit)
 do i=1,18
  x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];y(i)=i
 end do
 base%n_neighbors=5;base%gamma=.4_dp;base%random_state=seed;base%eigen_solver='arpack'
 if(solver==2)base%eigen_solver='lobpcg'
 select case(affinity)
 case(1);base%affinity='rbf';data=x
 case(2);base%affinity='nearest_neighbors';data=x
 case(3)
  base%affinity='precomputed';data=pairwise_distances(x,x)
  data=exp(-.4_dp*data**2)
 case(4);base%affinity='precomputed_nearest_neighbors';data=pairwise_distances(x,x)
 end select
 if(affinity<=2)then
  allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='map'
  if(storage==1)scaler%with_mean=.false.
  allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
 else
  allocate(graph%steps(1));graph%steps(1)%name='map';allocate(graph%steps(1)%model,source=base)
 end if
 if(storage==1)sparse=csr_from_dense(data)
 select case(kind)
 case(1)
  if(storage==1)then
   call graph%fit(sparse,y)
  else
   call graph%fit(data,y)
  end if
  select type(m=>graph%steps(size(graph%steps))%model)
  type is(spectral_embedding);z=m%embedding_;write(*,'(*(es25.16e3,1x))')real(m%n_features_in_,dp)
  end select
 case(2)
  if(storage==1)then
   mapped=graph%fit_transform_mixed(sparse);z=mapped%dense
  else
   z=graph%fit_transform(data)
  end if
  write(*,'(*(es25.16e3,1x))')real(size(z,2),dp)
 case(3)
  allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph)
  if(storage==1)then
   mapped=outer%fit_transform_mixed(sparse);z=mapped%dense
  else
   z=outer%fit_transform(data)
  end if
  write(*,'(*(es25.16e3,1x))')-embedding_score(outer,data)
 case(4:5)
  if(kind==4)then
   allocate(search%estimator,source=base)
  else
   allocate(search%estimator,source=graph)
  end if
  search%cv=3;search%scorer_func=>embedding_score
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='n_components'
  if(kind==5)search%param_grid(1)%axes(1)%name='map__n_components'
  search%param_grid(1)%axes(1)%values=[param(1),param(2)];call search%fit(data,y)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
  select type(m=>search%best_estimator_)
  type is(spectral_embedding);z=m%embedding_
  type is(pipeline)
   select type(t=>m%steps(size(m%steps))%model)
   type is(spectral_embedding);z=t%embedding_
   end select
  end select
 end select
 write(*,'(*(es25.16e3,1x))')matmul(z,transpose(z))
contains
 recursive real(dp)function embedding_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=0
  select type(model)
  type is(spectral_embedding);value=-sum(model%embedding_**2)
  type is(pipeline);value=embedding_score(model%steps(size(model%steps))%model,x)
  class default;call require(.false.,'unexpected score model')
  end select
 end function
end program
