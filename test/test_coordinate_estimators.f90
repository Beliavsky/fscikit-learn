program test_coordinate_estimators
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net,lasso
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(elastic_net)::dense,sparse,warm
 type(lasso)::l1
 type(csr_matrix)::x,big
 type(csc_matrix)::columns
 real(dp)::a(24,4),y(24),weights(24),targets(24,2)
 real(dp),allocatable::expected(:),prediction(:,:),large_y(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all))
 integer::i
 do i=1,24
  a(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i,dp))]
 end do
 y=2+3*a(:,1)-2*a(:,3);weights=1;weights(:2)=0;targets(:,1)=y;targets(:,2)=y*2
 x=csr_from_dense(a);columns=csc_from_csr(x)
 dense%alpha=.05_dp;dense%tol=1.e-10_dp;sparse=dense
 call dense%fit(a,y);call sparse%fit(x,y)
 call require(maxval(abs(dense%coef_-sparse%coef_))<1.e-8_dp,'dense and sparse coordinate estimators share objective')
 call require(sparse%n_features_in_==4.and.size(sparse%dual_gaps_)==1,'sparse estimator metadata and certificate')
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
 call dense%fit(a,y,weights);call sparse%fit(columns,y,weights)
 call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'coordinate estimators preserve full IEEE flags');call ieee_set_status(status)
 call require(maxval(abs(dense%coef_-sparse%coef_))<1.e-8_dp,'weighted centering agrees across dense and CSC')
 expected=sparse%coef_;warm=sparse;warm%warm_start=.true.;call warm%fit(x,y,weights)
 call require(maxval(abs(warm%coef_-expected))<1.e-8_dp,'warm sparse refit retains optimum')
 call sparse%fit(columns,targets,weights);prediction=sparse%predict_matrix(x)
 call require(all(shape(prediction)==[24,2]).and.size(sparse%n_iter_per_target_)==2,'independent multi-target sparse fits')
 call require(sparse%matrix_target_.and..not.allocated(sparse%coef_),'matrix rank uses full coefficient storage')
 l1%alpha=.05_dp;l1%positive=.true.;l1%selection='random';l1%random_state=17
 call l1%fit(columns,y,weights);call require(all(l1%coef_>=0).and.l1%l1_ratio==1,'positive seeded sparse Lasso')
 call l1%fit(a,y,weights);call require(all(l1%coef_>=0),'positive weighted dense Lasso')
 call sparse%fit(x,y,-2._dp);call dense%fit(a,y,ieee_value(0._dp,ieee_quiet_nan))
 call sparse%fit(x,y);call dense%fit(a,y)
 call require(maxval(abs(sparse%coef_-dense%coef_))<1.e-8_dp,'scalar weights are ignored as in Source')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 allocate(large_y(100000));large_y=0;large_y(100000)=1
 sparse=elastic_net();sparse%alpha=1.e-6_dp;sparse%fit_intercept=.false.;call sparse%fit(big,large_y)
 call require(size(sparse%coef_)==100000.and.sparse%coef_(100000)>0,'100000-square coordinate estimator never densifies')
 print *,'Coordinate estimators: dense/CSR/CSC, weights, warm starts, targets, seeded positivity, IEEE and large lifecycle: PASS'
end program
