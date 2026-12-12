program reference_kernel_feature_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler,skewed_chi2_sampler,polynomial_count_sketch
 use sklearn_kernel_composition,only:kernel_feature_fit_map,kernel_feature_names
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
 class(*),allocatable::base
 type(rbf_sampler)::g
 type(pipeline)::graph,outer,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(standard_scaler)::scaler
 type(ridge)::tail
 type(grid_search_cv)::search
 type(composition_matrix)::input,mapped,back
 type(feature_string),allocatable::names(:)
 character(:),allocatable::text(:)
 real(dp)::x(18,4),y(18)
 real(dp),allocatable::z(:,:),prediction(:)
 integer::kind,modelkind,storage,variant,seed,unit,i,j
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,modelkind,storage,variant,seed;close(unit)
 do i=1,18
  do j=1,4
   x(i,j)=abs(sin(.31_dp*i*j))+mod(i+j,3)*.1_dp
   if(mod(i+j,4)==0)x(i,j)=0
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,4)
 end do
 select case(modelkind)
 case(1);allocate(rbf_sampler::base)
 case(2);allocate(nystroem::base)
 case(3);allocate(additive_chi2_sampler::base)
 case(4);allocate(skewed_chi2_sampler::base)
 case(5);allocate(polynomial_count_sketch::base)
 end select
 select type(base)
 type is(rbf_sampler)
  base%n_components=5+2*variant;base%random_state=seed;base%gamma=.3_dp;base%gamma_scale=variant==1
 type is(nystroem)
  base%n_components=5+2*variant;base%random_state=seed;base%gamma=.8_dp
  if(variant==1)then
   base%kernel='laplacian';base%gamma=.7_dp
  end if
 type is(additive_chi2_sampler)
  base%sample_steps=2+variant
  if(variant==1)base%sample_interval=.3_dp
 type is(skewed_chi2_sampler)
  base%n_components=5+2*variant;base%random_state=seed;base%skewedness=1-.3_dp*variant
 type is(polynomial_count_sketch)
  base%n_components=5+2*variant;base%random_state=seed;base%gamma=.3_dp;base%coef0=1;base%degree=2+variant
 end select
 if(storage==0)then
  input%dense=x
 else
  input%sparse=csr_from_dense(x)
 end if
 scaler%with_mean=.false.
 tail%alpha=.5_dp;tail%solver='lsqr';tail%tol=1.e-12_dp
 if(kind==2.or.kind==3)then
  allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='project'
  allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
 else
  allocate(graph%steps(1));graph%steps(1)%name='project';allocate(graph%steps(1)%model,source=base)
 end if
 select case(kind)
 case(1)
  mapped=kernel_feature_fit_map(base,input);names=graph_names_after_fit()
 case(2)
  mapped=graph%fit_map_storage(input);names=graph%get_feature_names_out()
 case(3)
  allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph)
  mapped=outer%fit_map_storage(input);names=outer%get_feature_names_out()
 case(4)
  g%n_components=2;g%random_state=seed;g%gamma=.2_dp
  allocate(combined%transformer_list(2));combined%transformer_list(1)%name='g';combined%transformer_list(2)%name='p'
  allocate(combined%transformer_list(1)%model,source=g);allocate(combined%transformer_list(2)%model,source=base)
  if(storage==1)then
   mapped=combined%fit_transform_mixed(input%sparse)
  else
   mapped=combined%fit_transform_mixed(x)
  end if
  names=combined%get_feature_names_out()
 case(5)
  allocate(columns%transformers(2));columns%transformers(1)%name='project';columns%transformers(1)%columns=[1,3]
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
  if(modelkind==3)then
   search%param_grid(1)%axes(1)%name='project__sample_steps';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  end if
  call search%fit(x,y)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
 end subroutine
 function graph_names_after_fit()result(names)
  type(feature_string),allocatable::names(:),input_names(:)
  integer::i
  character(8)::index
  allocate(input_names(4))
  do i=1,4
   write(index,'(i0)')i-1;input_names(i)%text='x'//trim(index)
  end do
  names=kernel_feature_names(base,input_names)
 end function
end program
