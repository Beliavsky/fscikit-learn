program reference_mds_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_mds,only:mds
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 use sklearn_search_adapters,only:fit_search_native
 use sklearn_model_distances,only:pairwise_distances
 implicit none
 type(mds)::base
 type(pipeline)::graph,outer
 type(standard_scaler)::scaler
 type(grid_search_cv)::search
 real(dp)::x(18,3),y(18)
 real(dp),allocatable::z(:,:),data(:,:)
 integer::i,kind,metric,normalized,seed,unit,initial
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,metric,normalized,seed,initial;close(unit)
 do i=1,18
  x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];y(i)=i
 end do
 base%n_init=1;base%max_iter=5;base%random_state=seed;base%metric=metric==1
 select case(normalized)
 case(0);base%normalized_stress='auto'
 case(1);base%normalized_stress='false'
 case(2);base%normalized_stress='true'
 end select
 data=x
 if(kind==6.or.kind==7)then
  base%dissimilarity='precomputed';data=pairwise_distances(x,x)
 end if
 if(kind<=3.or.kind==5.or.kind==7)then
  if(kind==7)then
   allocate(graph%steps(1));graph%steps(1)%name='map';allocate(graph%steps(1)%model,source=base)
  else
   allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='map'
   allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
  end if
 end if
 select case(kind)
 case(1)
  call graph%fit(data,y)
  select type(m=>graph%steps(2)%model)
  type is(mds);z=m%embedding_;write(*,'(*(es25.16e3,1x))')m%stress_,real(m%n_iter_,dp),real(m%n_features_in_,dp)
  end select
 case(2)
  z=graph%fit_transform(data,y)
  select type(m=>graph%steps(2)%model)
  type is(mds);write(*,'(*(es25.16e3,1x))')m%stress_,real(m%n_iter_,dp),real(m%n_features_in_,dp)
  end select
 case(3)
  allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph)
  z=outer%fit_transform(data)
  write(*,'(*(es25.16e3,1x))')-stress_score(outer,data)
 case(4:7)
  if(kind==4.or.kind==6)then
   allocate(search%estimator,source=base)
  else
   allocate(search%estimator,source=graph)
  end if
  search%cv=3;search%scorer_func=>stress_score
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  if(kind==5.or.kind==7)then
   search%param_grid(1)%axes(1)%name='map__max_iter';search%param_grid(1)%axes(2)%name='map__n_components'
  else
   search%param_grid(1)%axes(1)%name='max_iter';search%param_grid(1)%axes(2)%name='n_components'
  end if
  search%param_grid(1)%axes(1)%values=[param(3),param(7)];search%param_grid(1)%axes(2)%values=[param(1),param(2)]
  if(initial==1)then
   call search%fit(data,y)
  else
   call search%fit(data)
  end if
  write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_,-stress_score(search%best_estimator_,data)
  select type(m=>search%best_estimator_)
  type is(mds);z=m%embedding_
  type is(pipeline)
   select type(t=>m%steps(size(m%steps))%model)
   type is(mds);z=t%embedding_
   end select
  end select
 end select
 write(*,'(*(es25.16e3,1x))')matmul(z,transpose(z))
contains
 recursive real(dp)function stress_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=0
  select type(model)
  type is(mds);value=-model%stress_
  type is(pipeline);value=stress_score(model%steps(size(model%steps))%model,x)
  class default;call require(.false.,'unexpected score estimator')
  end select
 end function
end program
