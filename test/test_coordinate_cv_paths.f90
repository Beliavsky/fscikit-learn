program test_coordinate_cv_paths
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net_cv,lasso_cv,elastic_net
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(elastic_net_cv)::dense,sparse,automatic
 type(lasso_cv)::l1
 type(elastic_net)::refit
 type(csr_matrix)::x,big
 type(csc_matrix)::columns
 real(dp)::a(18,4),y(18),w(18)
 real(dp),allocatable::large_y(:),saved(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all))
 integer::i
 do i=1,18
  a(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i,dp))]
 end do
 y=2+3*a(:,1)-2*a(:,3);w=1;w(:2)=0;x=csr_from_dense(a);columns=csc_from_csr(x)
 dense%alphas=[.1_dp,1._dp,.01_dp,0._dp];dense%l1_ratios=[.4_dp,1._dp];dense%cv=3;dense%tol=1.e-10_dp;sparse=dense
 call dense%fit(a,y,w)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
 call sparse%fit(columns,y,w)
 call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'coordinate CV preserves IEEE state');call ieee_set_status(status)
 call require(maxval(abs(dense%mse_path_-sparse%mse_path_))<1.e-7_dp,'weighted fold paths agree across dense and CSC')
 call require(dense%alpha_==sparse%alpha_.and.dense%l1_ratio_==sparse%l1_ratio_,'CV chooses same objective')
 refit%alpha=sparse%alpha_;refit%l1_ratio=sparse%l1_ratio_;refit%tol=sparse%tol;call refit%fit(x,y,w)
 call require(all(refit%coef_==sparse%coef_),'selected sparse coordinate model refitted on full data')
 automatic%n_alphas=4;automatic%cv=3;automatic%l1_ratios=[.2_dp,1._dp];call automatic%fit(x,y,w)
 call require(all(shape(automatic%alphas_)==[4,2]).and.all(automatic%alphas_>0),'weighted sparse automatic grids')
 l1%n_alphas=4;l1%cv=3;l1%positive=.true.;l1%selection='random';l1%random_state=17
 call l1%fit(columns,reshape(y,[18,1]),w)
 call require(l1%l1_ratio_==1.and.minval(l1%coef_)>=0,'positive random sparse LassoCV ignores ratio field')
 saved=l1%coef_;call l1%fit(columns,y,-1._dp);call l1%fit(columns,y,ieee_value(0._dp,ieee_quiet_nan))
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 allocate(large_y(100000));large_y=0;large_y(100000)=1
 sparse=elastic_net_cv();sparse%alphas=[1.e-6_dp,1.e-5_dp];sparse%l1_ratios=[.5_dp];sparse%cv=3;sparse%fit_intercept=.false.;sparse%max_iter=3
 call sparse%fit(big,large_y)
 call require(size(sparse%coef_)==100000.and.sparse%coef_(100000)>0,'100000-square sparse CV without dense design')
 print *,'Coordinate CV paths: dense/CSR/CSC, weighted folds, grids, scalar/column targets, random positivity, IEEE and large lifecycle: PASS'
end program
