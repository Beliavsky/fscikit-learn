program test_coordinate_composition
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net,lasso
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_recursive_selection,only:rfe
 use sklearn_model_selection,only:cross_val_score
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_from_csr
 implicit none
 type(elastic_net)::base,fresh
 type(select_from_model)::selector
 type(rfe)::recursive
 type(csr_matrix)::x,z
 real(dp)::a(24,4),y(24),w(24),target(24,2)
 real(dp),allocatable::saved(:),scores(:),reference(:)
 integer::i
 do i=1,24
  a(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i,dp))]
 end do
 y=2+3*a(:,1)-2*a(:,3);w=1;w(1)=0;target(:,1)=y;target(:,2)=y*2;x=csr_from_dense(a)
 base%alpha=.05_dp;base%tol=1.e-10_dp;base%warm_start=.true.;base%selection='random';base%random_state=17;fresh=base
 call base%fit(x,y,w);saved=base%coef_
 call selector%fit(a,y,base,sample_weight=w)
 select type(model=>selector%estimator_)
 type is(elastic_net)
  call fresh%fit(a,y,w);call require(all(model%coef_==fresh%coef_),'dense selector uses cold coordinate clone and weights')
 end select
 base%warm_start=.false.;call base%fit(csc_from_csr(x),target,w);base%warm_start=.true.
 z=selector%fit_transform(x,target,base,sample_weight=w)
 call require(z%n_cols>0,'sparse coordinate matrix fits compose with model selection')
 select type(model=>selector%estimator_)
 type is(elastic_net)
  fresh%warm_start=.false.;call fresh%fit(x,target,w)
  call require(all(model%coef_matrix_==fresh%coef_matrix_),'sparse selector clears warm matrix coefficients')
 end select
 base%warm_start=.false.;call base%fit(a,y);base%warm_start=.true.;saved=base%coef_
 recursive%n_features_to_select=2;call recursive%fit(a,y,base)
 call require(count(recursive%get_support())==2,'RFE resets fitted coordinate prototypes on changing widths')
 scores=cross_val_score(base,a,y,3);fresh=elastic_net();fresh%alpha=base%alpha;fresh%tol=base%tol
 fresh%selection=base%selection;fresh%random_state=base%random_state;reference=cross_val_score(fresh,a,y,3)
 call require(all(scores==reference).and.all(base%coef_==saved),'CV constructor clones preserve fitted prototype')
 print *,'Coordinate estimator composition: weighted selectors, matrix clones, RFE and CV: PASS'
end program
