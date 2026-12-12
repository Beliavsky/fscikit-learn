program reference_impute_search_driver
 use sklearn_common,only:dp
 use sklearn_simple_impute,only:simple_imputer
 use sklearn_knn_impute,only:knn_imputer
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_feature_composition,only:fit_model,transform_model,model_names,feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_pipeline,only:pipeline
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_sparse,only:csr_from_dense
 use sklearn_feature_storage,only:composition_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 class(*),allocatable::base
 type(simple_imputer)::simple
 type(knn_imputer)::knn
 type(missing_indicator)::indicator
 type(parameter_set)::settings
 type(pipeline)::graph,outer,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(grid_search_cv)::search
 type(ridge)::tail
 type(composition_matrix)::input,query,mapped
 type(feature_string)::supplied(4)
 type(feature_string),allocatable::names(:)
 real(dp)::x(18,4),q(5,4),y(18),marker
 real(dp),allocatable::z(:,:),prediction(:)
 integer::kind,modelkind,storage,variant,finite_marker,i,j,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,modelkind,storage,variant,finite_marker;close(unit)
 marker=ieee_value(0._dp,ieee_quiet_nan);if(finite_marker==1)marker=-9
 do i=1,18
  do j=1,4
   x(i,j)=sin(.31_dp*i*j)+.1_dp*mod(i+j,3)
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3)
  if(mod(i,3)==0)x(i,1)=marker
  if(mod(i,4)==0)x(i,3)=marker
  x(i,4)=marker
 end do
 q=x(:5,:)
 supplied=[feature_string('a'),feature_string('b'),feature_string('c'),feature_string('d')]
 select case(modelkind)
 case(1);allocate(base,source=simple)
 case(2);allocate(base,source=knn)
 case(3);allocate(base,source=indicator)
 end select
 allocate(settings%items(3))
 settings%items(1)%name='missing_values';settings%items(1)%value=param(marker)
 if(modelkind<3)then
  settings%items(2)%name='add_indicator';settings%items(2)%value=param(variant==1)
  settings%items(3)%name='keep_empty_features';settings%items(3)%value=param(variant==1)
 else
  settings%items(2)%name='features';settings%items(2)%value=param('missing-only')
  if(variant==1)settings%items(2)%value=param('all')
  settings%items(3)%name='error_on_new';settings%items(3)%value=param(variant==0)
 end if
 call set_search_params(base,settings)
 if(modelkind==1)then
  settings%items(1)%name='strategy';settings%items(1)%value=param('mean')
  if(variant==1)settings%items(1)%value=param('median')
 else if(modelkind==2)then
  settings%items(1)%name='weights';settings%items(1)%value=param('uniform')
  if(variant==1)settings%items(1)%value=param('distance')
 else
  settings%items(1)%name='features';settings%items(1)%value=settings%items(2)%value
 end if
 ! Apply one additional control without duplicate or unnamed parameter entries.
 block
  type(parameter_set)::extra
  allocate(extra%items(1));extra%items(1)=settings%items(1);call set_search_params(base,extra)
 end block
 if(storage==1)then
  input%sparse=csr_from_dense(x);query%sparse=csr_from_dense(q)
 else
  input%dense=x;query%dense=q
 end if
 if(kind==1.or.kind==7)then
  if(storage==0)then
   if(kind==7)then
    call fit_model(base,x,supplied)
   else
    call fit_model(base,x)
   end if
   mapped%dense=transform_model(base,q)
  else
   block
    use sklearn_feature_composition,only:sparse_fit_model,sparse_transform_model
    call sparse_fit_model(base,input%sparse);mapped=sparse_transform_model(base,query%sparse)
   end block
  end if
  if(variant==0)then
   do i=1,4
    block
     character(8)::text
     write(text,'(i0)')i-1;supplied(i)%text='x'//trim(text)
    end block
   end do
  end if
  if(kind==7)then
   select type(base)
   type is(knn_imputer);names=base%get_feature_names_out()
   end select
  else
   names=model_names(base,supplied)
  end if
 else if(kind==4)then
  indicator%missing_values=marker;indicator%features='all';indicator%error_on_new=.false.
  allocate(combined%transformer_list(2));combined%transformer_list(1)%name='impute';combined%transformer_list(2)%name='mask'
  allocate(combined%transformer_list(1)%model,source=base);allocate(combined%transformer_list(2)%model,source=indicator)
  if(storage==0)then
   mapped=combined%fit_transform_mixed(x);mapped=combined%transform_mixed(q)
  else
   mapped=combined%fit_transform_mixed(input%sparse);mapped=combined%transform_mixed(query%sparse)
  end if
  names=combined%get_feature_names_out()
 else if(kind==5)then
  allocate(columns%transformers(1));columns%transformers(1)%name='impute';columns%transformers(1)%columns=[1,3]
  allocate(columns%transformers(1)%model,source=base)
  columns%remainder%action='drop'
  if(storage==0)then
   mapped=columns%fit_transform_mixed(x);mapped=columns%transform_mixed(q)
  else
   mapped=columns%fit_transform_mixed(input%sparse);mapped=columns%transform_mixed(query%sparse)
  end if
  names=columns%get_feature_names_out()
 else
  tail%alpha=.5_dp;tail%solver='lsqr';tail%tol=1.e-12_dp
  allocate(graph%steps(2));graph%steps(1)%name='impute';graph%steps(2)%name='ridge'
  allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
  if(kind==3)then
   allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph);graph=outer
  end if
  if(kind==6)then
   allocate(search%estimator,source=graph);search%cv=3
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
   select case(modelkind)
   case(1)
    search%param_grid(1)%axes(1)%name='impute__strategy';search%param_grid(1)%axes(1)%values=[param('mean'),param('median')]
   case(2)
    search%param_grid(1)%axes(1)%name='impute__n_neighbors';search%param_grid(1)%axes(1)%values=[param(1),param(3)]
   case(3)
    search%param_grid(1)%axes(1)%name='impute__features';search%param_grid(1)%axes(1)%values=[param('all'),param('missing-only')]
   end select
   call search%fit(x,y);prediction=search%predict(q)
   write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
   write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_,prediction
  else
   if(storage==0)then
    call graph%fit(x,y);prediction=graph%predict(q)
   else
    call graph%fit(input%sparse,y);prediction=graph%predict(query%sparse)
   end if
   write(*,'(*(es25.16e3,1x))')prediction
  end if
 end if
 if(allocated(mapped%dense).or.allocated(mapped%sparse))then
  write(*,'(*(es25.16e3,1x))')real(merge(1,0,mapped%is_sparse()),dp)
  z=mapped%to_dense();write(*,'(*(es25.16e3,1x))')z
 end if
 if(allocated(names))then
  do i=1,size(names)
   write(*,'(a)')'NAME '//names(i)%text
  end do
 end if
end program
