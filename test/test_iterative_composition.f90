program test_iterative_composition
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(iterative_imputer)::imputer
 type(pipeline)::graph,copy,fresh
 type(feature_union)::combined
 type(column_transformer)::columns,hot,cold
 type(composition_matrix)::mapped
 real(dp)::x(18,4),q(6,4)
 real(dp),allocatable::z(:,:),a(:,:),b(:,:)
 integer::i,j
 character(24)::arg
 call get_command_argument(1,arg)
 do i=1,18
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 q=x(:6,:)
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0;imputer%random_state=42
 allocate(graph%steps(1));graph%steps(1)%name='impute';allocate(graph%steps(1)%model,source=imputer)
 if(arg=='sparse')then
  mapped=graph%fit_transform_mixed(csr_from_dense(x));error stop 'sparse iterative input accepted'
 else if(arg=='weights')then
  z=graph%fit_transform(x,sample_weight=spread(1._dp,1,18));error stop 'iterative weights accepted'
 end if
 z=graph%fit_transform(x);a=graph%transform(q);b=graph%transform_mutable(q)
 call require(all(a==b),'deterministic read-only and mutable transforms agree')
 imputer%sample_posterior=.true.;deallocate(graph%steps(1)%model);allocate(graph%steps(1)%model,source=imputer)
 z=graph%fit_transform(x);copy=graph
 if(arg=='readonly')then
  a=graph%transform(q);error stop 'posterior readonly replay accepted'
 end if
 a=graph%transform_mutable(q);b=copy%transform_mutable(q)
 call require(all(a==b),'fitted pipeline copy owns independent RNG sequence')
 b=graph%transform_mutable(q);call require(maxval(abs(a-b))>1.e-8_dp,'pipeline posterior RNG progresses')
 call require(.not.graph%can_inverse(),'iterative pipeline has no inverse')
 allocate(combined%transformer_list(1));combined%transformer_list(1)%name='impute'
 allocate(combined%transformer_list(1)%model,source=imputer);mapped=combined%fit_transform_mixed(x)
 a=combined%transform_mutable(q);b=combined%transform_mutable(q)
 call require(maxval(abs(a-b))>1.e-8_dp,'union updates its fitted branch RNG')
 allocate(columns%transformers(1));columns%transformers(1)%name='impute';columns%transformers(1)%columns=[1,2,3]
 allocate(columns%transformers(1)%model,source=imputer);mapped=columns%fit_transform_mixed(x)
 a=columns%transform_mutable(q);b=columns%transform_mutable(q)
 call require(maxval(abs(a-b))>1.e-8_dp,'column transformer updates fitted branch RNG')
 allocate(fresh%steps(1));fresh%steps(1)%name='impute';allocate(fresh%steps(1)%model,source=imputer)
 allocate(hot%transformers(1),cold%transformers(1))
 hot%transformers(1)%name='nested';cold%transformers(1)%name='nested'
 hot%transformers(1)%columns=[1,2,3];cold%transformers(1)%columns=[1,2,3]
 allocate(hot%transformers(1)%model,source=graph);allocate(cold%transformers(1)%model,source=fresh)
 mapped=hot%fit_transform_mixed(x);a=mapped%to_dense()
 mapped=cold%fit_transform_mixed(x);b=mapped%to_dense()
 call require(all(a==b),'prefitted nested pipeline constructor clone resets RNG')
 a=hot%transform_mutable(q);b=cold%transform_mutable(q)
 call require(all(a==b),'nested cloned query RNG matches a fresh prototype')
 print *,'iterative composition fits, mutable RNG ownership and readonly guards passed'
end program
