program test_isomap_sparse_features
 use sklearn_common,only:dp,require
 use sklearn_manifold,only:isomap
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_pipeline,only:pipeline
 use sklearn_linear_model,only:ridge
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_search_adapters,only:reset_search_clone
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(isomap)::sparse_model,dense_model
 type(csr_matrix)::sx,sq
 type(pipeline)::graph
 type(ridge)::tail
 type(feature_union)::combined
 type(column_transformer)::columns
 type(composition_matrix)::mapped
 real(dp)::x(23,17),q(6,17),y(23)
 real(dp),allocatable::z(:,:),expected(:,:)
 integer::i,j,k
 character(20)::arg
 call get_command_argument(1,arg)
 do j=1,17
  do i=1,23
   x(i,j)=0
   if(mod(i+3*j,5)==0.or.mod(2*i+j,7)==0)x(i,j)=sin(.17_dp*i*j)+.031_dp*i
  end do
 end do
 q=x(3:8,:);q(:,2)=q(:,2)+.07_dp;y=sin(.3_dp*[(i,i=1,23)])
 sx=csr_from_dense(x);sq=csr_from_dense(q)
 sparse_model%n_neighbors=4;sparse_model%eigen_solver='dense';sparse_model%n_components=2
 select case(trim(arg))
 case('metric');sparse_model%metric='minkowski';sparse_model%p=3;call sparse_model%fit(sx);error stop 'metric guard missed'
 case('nan');sx%data(1)=ieee_value(0._dp,ieee_quiet_nan);call sparse_model%fit(sx);error stop 'NaN guard missed'
 case('width');call sparse_model%fit(sx);sq%n_cols=18;z=sparse_model%transform(sq);error stop 'width guard missed'
 end select
 do k=1,3
  select case(k)
  case(1);sparse_model%metric='euclidean'
  case(2);sparse_model%metric='manhattan'
  case(3);sparse_model%metric='cosine'
  end select
  dense_model=sparse_model
  call sparse_model%fit(sx);call dense_model%fit(x)
  call require(.not.allocated(sparse_model%x_fit_),'sparse training must not retain dense features')
  call require(maxval(abs(sparse_model%dist_matrix_-dense_model%dist_matrix_))<1.e-10_dp,'sparse feature geodesics')
  expected=dense_model%transform(q);z=sparse_model%transform(sq)
  call require(maxval(abs(z-expected))<1.e-9_dp,'sparse fit and sparse query')
  z=sparse_model%transform(q);call require(maxval(abs(z-expected))<1.e-9_dp,'sparse fit dense query')
  z=dense_model%transform(sq);call require(maxval(abs(z-expected))<1.e-9_dp,'dense fit sparse query')
 end do
 sparse_model%metric='euclidean';sx%n_cols=200000;sq%n_cols=200000
 call sparse_model%fit(sx);z=sparse_model%transform(sq)
 dense_model%metric='euclidean';call dense_model%fit(x);expected=dense_model%transform(q)
 call require(maxval(abs(z-expected))<1.e-9_dp,'wide sparse feature storage')
 call require(sparse_model%n_features_in_==200000.and..not.allocated(sparse_model%x_fit_),'wide sparse ownership')
 sx=csr_from_dense(x);sq=csr_from_dense(q)
 allocate(graph%steps(2));graph%steps(1)%name='map';graph%steps(2)%name='ridge'
 allocate(graph%steps(1)%model,source=sparse_model);allocate(graph%steps(2)%model,source=tail)
 call graph%fit(sx,y);call require(all(abs(graph%predict(q))<10),'sparse feature Pipeline prediction')
 allocate(combined%transformer_list(1));combined%transformer_list(1)%name='map'
 allocate(combined%transformer_list(1)%model,source=sparse_model)
 mapped=combined%fit_transform_mixed(sx);call require(allocated(mapped%dense),'sparse feature FeatureUnion output')
 allocate(columns%transformers(1));columns%transformers(1)%name='map';columns%transformers(1)%columns=[2,4,6,9]
 allocate(columns%transformers(1)%model,source=sparse_model)
 mapped=columns%fit_transform_mixed(sx);call require(mapped%n_cols()==2,'sparse feature ColumnTransformer')
 call reset_search_clone(sparse_model);call require(.not.allocated(sparse_model%embedding_),'sparse feature clone reset')
 call sparse_model%fit(x);z=sparse_model%transform(sq)
 call require(sparse_model%n_features_in_==17.and.allocated(sparse_model%x_fit_),'dense refit resets sparse storage')
 print *,'Isomap sparse feature native passed'
end program
