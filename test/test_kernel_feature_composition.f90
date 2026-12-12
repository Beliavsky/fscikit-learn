program test_kernel_feature_composition
 use sklearn_common,only:dp,require
 use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler,skewed_chi2_sampler,polynomial_count_sketch
 use sklearn_kernel_composition,only:kernel_feature_fit_map,kernel_feature_map,reset_kernel_feature,set_kernel_feature_parameter
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_from_dense
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_search_adapters,only:reset_search_clone,set_search_params,search_pairwise
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_linear_model,only:ridge
 implicit none
 type(rbf_sampler)::rbf
 type(nystroem)::ny
 type(additive_chi2_sampler)::chi
 type(skewed_chi2_sampler)::skew
 type(polynomial_count_sketch)::poly
 class(*),allocatable::base
 type(pipeline)::graph,prefix
 type(feature_union)::combined
 type(column_transformer)::selected
 type(composition_matrix)::input,mapped,query
 type(feature_string),allocatable::names(:)
 type(parameter_set)::settings
 type(ridge)::tail,direct
 real(dp)::x(18,4),y(18),weights(18)
 real(dp),allocatable::z(:,:),expected(:,:),prediction(:),actual(:)
 integer::i,j,kind
 logical::handled
 character(24)::arg
 call get_command_argument(1,arg)
 do i=1,18
  do j=1,4
   x(i,j)=abs(sin(.31_dp*i*j))+mod(i+j,3)*.1_dp
   if(mod(i+j,4)==0)x(i,j)=0
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,4)
 end do
 rbf%n_components=5;rbf%gamma=.3_dp;ny%n_components=5;ny%gamma=.3_dp
 skew%n_components=5;poly%n_components=5;poly%gamma=.3_dp;poly%coef0=1
 input%sparse=csr_from_dense(x)
 if(arg=='skew_sparse')then
  mapped=kernel_feature_fit_map(skew,input);error stop 'sparse SkewedChi2 accepted'
 else if(arg=='interval_negative')then
  call set_kernel_feature_parameter(chi,'sample_interval',param(-1._dp),handled);error stop 'numeric None sentinel accepted'
 end if
 tail%alpha=.5_dp;tail%solver='lsqr';tail%tol=1.e-12_dp
 do kind=1,5
  if(allocated(base))deallocate(base)
  select case(kind)
  case(1);allocate(base,source=rbf)
  case(2);allocate(base,source=ny)
  case(3);allocate(base,source=chi)
  case(4);allocate(base,source=skew)
  case(5);allocate(base,source=poly)
  end select
  graph=pipeline();allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
  allocate(graph%steps(1)%model,source=base);allocate(graph%steps(2)%model,source=tail)
  if(kind==4)then
   input=composition_matrix();input%dense=x;call graph%fit(x,y);actual=graph%predict(x)
  else
   input=composition_matrix();input%sparse=csr_from_dense(x);call graph%fit(input%sparse,y);actual=graph%predict(input%sparse)
  end if
  mapped=kernel_feature_fit_map(base,input);z=mapped%to_dense();direct=tail;call direct%fit(z,y);prediction=direct%predict(z)
  call require(maxval(abs(actual-prediction))<1.e-10_dp,'kernel map Pipeline regressor coordinates')
  prefix=graph%slice(1,1);query=prefix%map_storage(input);names=prefix%get_feature_names_out()
  call require(query%n_cols()==size(z,2).and.size(names)==size(z,2),'kernel map prefix output width and names')
  if(kind==3)call require(allocated(query%sparse),'additive CSR output preserved')
  call require(.not.prefix%can_inverse(),'kernel maps have no inverse_transform')
  if(arg=='inverse')then
   expected=prefix%inverse_transform(z);error stop 'kernel inverse accepted'
  else if(arg=='weights')then
   weights=1;expected=prefix%fit_transform(x,sample_weight=weights);error stop 'kernel fit weights accepted'
  end if
  call reset_search_clone(prefix)
  select type(m=>prefix%steps(1)%model)
  type is(rbf_sampler);call require(.not.allocated(m%random_weights_).and.m%n_features_in_==0,'RBF clone clears learned draws')
  type is(nystroem);call require(.not.allocated(m%normalization_).and..not.allocated(m%component_indices_),'Nystroem clone clears landmarks')
  type is(additive_chi2_sampler);call require(m%n_features_in_==0.and.m%sample_interval==-1,'additive clone retains None interval')
  type is(skewed_chi2_sampler);call require(.not.allocated(m%random_weights_),'skewed clone clears learned draws')
  type is(polynomial_count_sketch);call require(.not.allocated(m%index_hash_),'sketch clone clears hashes')
  end select
 end do
 allocate(settings%items(2));settings%items(1)%name='gamma';settings%items(1)%value=param('scale')
 settings%items(2)%name='n_components';settings%items(2)%value=param(7);call set_search_params(rbf,settings)
 call require(rbf%gamma_scale.and.rbf%n_components==7,'RBF typed gamma-scale controls')
 ny%kernel='precomputed';call require(.not.search_pairwise(ny),'Source Nystroem pairwise tag remains false')
 combined=feature_union();allocate(combined%transformer_list(2));combined%transformer_list(1)%name='rbf';combined%transformer_list(2)%name='chi'
 allocate(combined%transformer_list(1)%model,source=rbf);allocate(combined%transformer_list(2)%model,source=chi)
 input=composition_matrix();input%sparse=csr_from_dense(x);mapped=combined%fit_transform_mixed(input%sparse);names=combined%get_feature_names_out()
 call require(allocated(mapped%sparse).and.names(1)%text=='rbf__rbfsampler0','kernel FeatureUnion mixed stacking')
 allocate(selected%transformers(1));selected%transformers(1)%name='chi';selected%transformers(1)%columns=[1,3]
 allocate(selected%transformers(1)%model,source=chi);mapped=selected%fit_transform_mixed(input%sparse);names=selected%get_feature_names_out()
 call require(size(names)==6.and.index(names(1)%text,'chi__additivechi2sampler_')==1,'additive ColumnTransformer names')
 print *,'five kernel feature maps in compositions and search adapters passed'
end program
