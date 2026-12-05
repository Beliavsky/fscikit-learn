program test_coordinate_cv_composition
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net_cv,lasso_cv
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_recursive_selection,only:rfe
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_from_csr
 implicit none
 type(elastic_net_cv)::base,direct
 type(lasso_cv)::l1
 type(select_from_model)::selector
 type(rfe)::recursive
 type(csr_matrix)::x,z
 real(dp)::a(18,4),y(18),w(18)
 real(dp),allocatable::saved(:)
 integer::i
 do i=1,18
  a(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i,dp))]
 end do
 y=2+3*a(:,1)-2*a(:,3);w=1;w(:2)=0;x=csr_from_dense(a)
 base%alphas=[.1_dp,.01_dp];base%l1_ratios=[.5_dp,1._dp];base%cv=3;base%tol=1.e-10_dp;direct=base
 call base%fit(x,y,w);saved=base%coef_
 z=selector%fit_transform(csc_from_csr(x),y,base,sample_weight=w);call direct%fit(x,y,w)
 select type(model=>selector%estimator_)
 type is(elastic_net_cv)
  call require(model%alpha_==direct%alpha_.and.model%l1_ratio_==direct%l1_ratio_,'sparse selector coordinate CV choices')
  call require(all(model%coef_==direct%coef_),'sparse selector coordinate CV constructor clone')
 end select
 call require(all(base%coef_==saved).and.z%n_cols>0,'coordinate CV prototype unchanged')
 call selector%fit(a,reshape(y,[18,1]),base,sample_weight=w)
 l1%alphas=[.1_dp,.01_dp];l1%cv=3;z=selector%fit_transform(x,y,l1,sample_weight=w)
 call require(z%n_cols>0,'sparse LassoCV selector route')
 recursive%n_features_to_select=2;call recursive%fit(a,y,base)
 call require(count(recursive%get_support())==2,'coordinate CV composes with RFE')
 print *,'Coordinate CV composition: weighted dense/sparse selectors, column targets, clones and RFE: PASS'
end program
