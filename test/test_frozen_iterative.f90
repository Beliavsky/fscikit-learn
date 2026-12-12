program test_frozen_iterative
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_frozen,only:frozen_estimator
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_preprocessing,only:standard_scaler
 implicit none
 type(iterative_imputer),target::imputer,manual
 type(frozen_estimator),target::frozen,nested,copy
 type(feature_union),target::combined
 type(column_transformer),target::columns
 type(pipeline)::graph
 type(standard_scaler),target::scaler
 type(csr_matrix)::sparse
 type(composition_matrix)::mapped
 real(dp)::x(18,3)
 real(dp),allocatable::a(:,:),b(:,:)
 type(feature_string),allocatable::names(:)
 character(220)::input_names(3)
 integer::i
 character(32)::mode
 do i=1,18
  x(i,:)=[sin(.3_dp*i),cos(.2_dp*i),real(i,dp)/18]
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,2)=-99
 end do
 imputer%missing_is_nan=.false.;imputer%missing_values=-99
 imputer%random_state=42;imputer%sample_posterior=.true.;imputer%max_iter=2;imputer%tol=0
 frozen%estimator=>imputer
 call get_command_argument(1,mode)
 if(trim(mode)=='unfitted')then
  call frozen%fit();error stop 'unfitted frozen imputer was accepted'
 end if
 call require(.not.frozen%is_fitted(),'unfitted iterative imputer metadata')
 call imputer%fit(x);manual=imputer
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'frozen iterative fit metadata')
 call require(frozen%can_transform().and..not.frozen%has_method('fit_transform'),'frozen iterative capabilities')
 if(trim(mode)=='readonly')then
  a=frozen%transform(x);error stop 'posterior readonly frozen transform was accepted'
 else if(trim(mode)=='sparse')then
  sparse=csr_from_dense(x);mapped=frozen%transform_mixed_mutable(sparse)
  error stop 'sparse iterative input was accepted'
 end if
 call frozen%fit('ignored',-1,sample_weight=-99)
 a=frozen%transform_mutable(x);b=manual%transform(x)
 call require(all(a==b),'frozen no-op fit preserves fitted posterior state')
 copy=frozen;nested%estimator=>copy
 a=nested%transform_mutable(x);b=manual%transform(x)
 call require(all(a==b),'nested copied frozen wrappers share the live target')
 a=imputer%transform(x);b=manual%transform(x)
 call require(all(a==b),'frozen transform advances external target RNG')
 allocate(graph%steps(1));graph%steps(1)%name='frozen'
 allocate(graph%steps(1)%model,source=frozen)
 a=graph%fit_transform(x);b=manual%transform(x)
 call require(all(a==b),'pipeline fit-transform delegates frozen transform once without refit')
 a=graph%transform_mutable(x);b=manual%transform(x)
 call require(all(a==b),'pipeline mutable map enters frozen owner')
 call scaler%fit(x);call frozen%set_params(scaler)
 a=frozen%transform_mutable(x);b=scaler%transform(x)
 call require(all(a==b),'mutable frozen query observes target rebinding')
 sparse=csr_from_dense(x);scaler%with_mean=.false.
 mapped=frozen%transform_mixed_mutable(sparse)
 call require(mapped%is_sparse(),'frozen mutable mapping preserves sparse scaler output')
 do i=1,3
  input_names(i)=repeat(achar(iachar('a')+i-1),220)
 end do
 call imputer%fit(x,input_names);frozen%estimator=>imputer
 names=frozen%get_feature_names_out()
 call require(names(1)%text==input_names(1).and.len(names(1)%text)==220,'frozen learned names retain full text')
 nested%estimator=>frozen;names=nested%get_feature_names_out()
 call require(names(3)%text==input_names(3),'nested frozen default names reach the live target')
 allocate(combined%transformer_list(1));combined%transformer_list(1)%name='scale'
 allocate(combined%transformer_list(1)%model,source=scaler)
 frozen%estimator=>combined
 call require(.not.frozen%is_fitted(),'unfitted unnamed union is not frozen-ready')
 call combined%fit(x)
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'fitted unnamed union metadata')
 allocate(columns%transformers(1));columns%transformers(1)%name='scale';columns%transformers(1)%columns=[1,2,3]
 allocate(columns%transformers(1)%model,source=scaler)
 frozen%estimator=>columns
 call require(.not.frozen%is_fitted(),'unfitted unnamed columns are not frozen-ready')
 call columns%fit(x)
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'fitted unnamed column metadata')
 print *,'frozen iterative metadata, no-op fit and shared mutable target passed'
end program
