program reference_projection_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 class(gaussian_random_projection),allocatable::base
 type(gaussian_random_projection)::g
 type(pipeline)::graph,outer,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(standard_scaler)::scaler
 type(ridge)::tail
 type(grid_search_cv)::search
 type(composition_matrix)::input,mapped,back
 type(feature_string),allocatable::names(:)
 character(:),allocatable::text(:)
 real(dp)::x(20,6),y(20)
 real(dp),allocatable::z(:,:),prediction(:)
 integer::kind,modelkind,storage,component_storage,output,cache,seed,unit,i,j
 real(dp)::density
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,modelkind,storage,component_storage,output,cache,seed,density;close(unit)
 do i=1,20
  do j=1,6
   x(i,j)=sin(.17_dp*i*j)+cos(.31_dp*(i+j))
   if(mod(i+j,3)==0)x(i,j)=0
  end do
  y(i)=x(i,1)-2*x(i,2)+.3_dp*x(i,6)
 end do
 if(modelkind==0)then
  allocate(gaussian_random_projection::base)
 else
  allocate(sparse_random_projection::base)
 end if
 base%n_components=3;base%random_state=seed;base%compute_inverse_components=cache==1
 select type(base)
 type is(sparse_random_projection)
  base%density=density;base%dense_output=output==1;base%store_sparse_components=component_storage==1
 end select
 if(storage==0)then
  input%dense=x
 else
  input%sparse=csr_from_dense(x);scaler%with_mean=.false.
 end if
 tail%alpha=.5_dp;tail%solver='lsqr';tail%tol=1.e-12_dp
 if(kind==2.or.kind==3)then
  allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='project'
  allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
 else
  allocate(graph%steps(1));graph%steps(1)%name='project';allocate(graph%steps(1)%model,source=base)
 end if
 select case(kind)
 case(1)
  mapped=base%fit_map_storage(input);back=base%inverse_storage(mapped);text=base%get_feature_names_out()
 case(2)
  mapped=graph%fit_map_storage(input);back=graph%inverse_storage(mapped);names=graph%get_feature_names_out()
 case(3)
  allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph)
  mapped=outer%fit_map_storage(input);back=outer%inverse_storage(mapped);names=outer%get_feature_names_out()
 case(4)
  g%n_components=2;g%random_state=seed
  allocate(combined%transformer_list(2));combined%transformer_list(1)%name='g';combined%transformer_list(2)%name='p'
  allocate(combined%transformer_list(1)%model,source=g);allocate(combined%transformer_list(2)%model,source=base)
  if(storage==1)then
   mapped=combined%fit_transform_mixed(input%sparse)
  else
   mapped=combined%fit_transform_mixed(x)
  end if
  names=combined%get_feature_names_out()
 case(5)
  allocate(columns%transformers(2));columns%transformers(1)%name='project';columns%transformers(1)%columns=[1,3,6]
  columns%transformers(2)%name='keep';columns%transformers(2)%columns=[2,4];columns%transformers(2)%action='passthrough'
  allocate(columns%transformers(1)%model,source=base);columns%sparse_threshold=.8_dp
  if(storage==1)then
   mapped=columns%fit_transform_mixed(input%sparse)
  else
   mapped=columns%fit_transform_mixed(x)
  end if
  names=columns%get_feature_names_out()
 case(6:7)
  deallocate(graph%steps);allocate(graph%steps(2));graph%steps(1)%name='project';graph%steps(2)%name='ridge'
  allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
  if(kind==6)then
   if(storage==1)then
    call graph%fit(input%sparse,y);prediction=graph%predict(input%sparse)
   else
    call graph%fit(x,y);prediction=graph%predict(x)
   end if
   prefix=graph%slice(1,1);mapped=prefix%map_storage(input);names=prefix%get_feature_names_out()
  else
   allocate(search%estimator,source=graph);call fit_search('project__n_components');prediction=search%predict(x)
  end if
  write(*,'(*(es25.16e3,1x))')prediction
 case(8)
  allocate(search%estimator,source=base);search%scorer_func=>reconstruction_score;call fit_search('n_components')
 end select
 if(allocated(mapped%dense).or.allocated(mapped%sparse))then
  write(*,'(*(es25.16e3,1x))')real(merge(1,0,mapped%is_sparse()),dp)
  z=mapped%to_dense();write(*,'(*(es25.16e3,1x))')z
 end if
 if(allocated(back%dense))write(*,'(*(es25.16e3,1x))')back%dense
 if(allocated(text))then
  do i=1,size(text)
   write(*,'(a)')'NAME '//text(i)
  end do
 else if(allocated(names))then
  do i=1,size(names)
   write(*,'(a)')'NAME '//names(i)%text
  end do
 end if
contains
 subroutine fit_search(axis)
  character(*),intent(in)::axis
  search%cv=3;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name=axis;search%param_grid(1)%axes(1)%values=[param(2),param(3)]
  call search%fit(x,y)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
 end subroutine
 real(dp)function reconstruction_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp),allocatable::z(:,:),back(:,:)
  value=0
  select type(model)
  class is(gaussian_random_projection)
   z=model%transform(x);back=model%inverse_transform(z);value=-sum((x-back)**2)/size(x)
  class default;call require(.false.,'unexpected projection scorer model')
  end select
 end function
end program
