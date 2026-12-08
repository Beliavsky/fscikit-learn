program test_decomposition_composition
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_fast_ica,only:fast_ica
 use sklearn_factor_analysis,only:factor_analysis
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(fast_ica)::ica
 type(factor_analysis)::fa
 type(kernel_pca)::kpca
 type(pipeline)::model,prefix,invertible
 type(feature_union)::combined
 type(column_transformer)::selected
 type(ridge)::tail,direct
 type(csr_matrix)::sparse
 type(feature_string),allocatable::names(:)
 real(dp)::x(31,3),y(31)
 real(dp),allocatable::z(:,:),expected(:,:),q(:,:),prediction(:)
 character(:),allocatable::text(:)
 integer::i,kind
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)+.2_dp*cos(1.1_dp*i)]
  y(i)=1+2*x(i,1)-x(i,2)
 end do
 ica%n_components=2;ica%max_iter=1;fa%n_components=2;fa%max_iter=1
 kpca%n_components=2;kpca%kernel='rbf';kpca%gamma=.4_dp;kpca%fit_inverse_transform=.true.
 tail%alpha=.3_dp
 do kind=1,3
  model=pipeline();allocate(model%steps(2));model%steps(1)%name='reduce';model%steps(2)%name='ridge'
  select case(kind)
  case(1);allocate(model%steps(1)%model,source=ica);expected=ica%fit_transform(x);text=ica%get_feature_names_out()
  case(2);allocate(model%steps(1)%model,source=fa);expected=fa%fit_transform(x);text=fa%get_feature_names_out()
  case(3);allocate(model%steps(1)%model,source=kpca);expected=kpca%fit_transform(x);text=kpca%get_feature_names_out()
  end select
  allocate(model%steps(2)%model,source=tail);call model%fit(x,y)
  direct=tail;call direct%fit(expected,y);prediction=direct%predict(expected)
  call require(maxval(abs(model%predict(x)-prediction))<1.e-10_dp,'decomposition Pipeline ridge delegates coordinates')
  prefix=model%slice(1,1);z=prefix%transform(x);names=prefix%get_feature_names_out()
  call require(maxval(abs(z-expected))<1.e-10_dp,'decomposition prefix transform')
  call require(size(names)==2.and.names(1)%text==text(1),'decomposition prefix feature names')
  if(kind==2)then
   call require(.not.prefix%can_inverse(),'FactorAnalysis Pipeline has no inverse')
  else
   call require(prefix%can_inverse(),'invertible decomposition Pipeline')
   q=prefix%inverse_transform(z)
   if(kind==1)then
    call require(maxval(abs(q-ica%inverse_transform(z)))<1.e-10_dp,'FastICA Pipeline inverse')
   else
    call require(maxval(abs(q-kpca%inverse_transform(z)))<1.e-10_dp,'KernelPCA Pipeline preimage')
   end if
  end if
 end do
 allocate(combined%transformer_list(3))
 combined%transformer_list(1)%name='ica';allocate(combined%transformer_list(1)%model,source=ica)
 combined%transformer_list(2)%name='fa';allocate(combined%transformer_list(2)%model,source=fa)
 combined%transformer_list(3)%name='kpca';allocate(combined%transformer_list(3)%model,source=kpca)
 z=combined%fit_transform(x);names=combined%get_feature_names_out()
 call require(all(shape(z)==[31,6]).and.names(3)%text=='fa__factoranalysis0','decomposition FeatureUnion names/width')
 allocate(selected%transformers(1));selected%transformers(1)%name='latent';selected%transformers(1)%columns=[3,1]
 allocate(selected%transformers(1)%model,source=fa);z=selected%fit_transform(x);names=selected%get_feature_names_out()
 call require(all(shape(z)==[31,2]).and.names(1)%text=='latent__factoranalysis0','decomposition ColumnTransformer')
 sparse=csr_from_dense(x);invertible=pipeline();allocate(invertible%steps(1));invertible%steps(1)%name='kernel'
 kpca%fit_inverse_transform=.false.;allocate(invertible%steps(1)%model,source=kpca)
 call invertible%fit(sparse);z=invertible%transform(x);names=invertible%get_feature_names_out()
 call kpca%fit(sparse);expected=kpca%transform(x)
 call require(maxval(abs(z-expected))<1.e-10_dp.and.names(1)%text=='kernelpca0','CSR KernelPCA Pipeline')
 print *,'decomposition composition native passed'
end program
