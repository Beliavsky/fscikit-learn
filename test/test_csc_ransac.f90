program test_csc_ransac
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:ransac_regressor
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use sklearn_model_selection_features,only:select_from_model
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(ransac_regressor)::model,reference,single,large
 type(csc_matrix)::x,big
 type(select_from_model)::selector
 type(ieee_status_type)::status
 real(dp)::a(41,3),y(41,2),w(41),score
 real(dp),allocatable::saved(:,:),large_y(:),prediction(:,:)
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 do i=1,41
  a(i,:)=[real(i,dp),sin(real(i,dp)),cos(real(2*i,dp))]
 end do
 y(:,1)=.03_dp*a(:,1)+1.2_dp*a(:,2)+.7_dp+.01_dp*cos(3*a(:,1));y(:,2)=2*y(:,1)+.2_dp
 y(::7,:)=y(::7,:)+4;w=.5_dp+.2_dp*mod([(i,i=1,41)],3);x=csc_from_dense(a)
 model%random_state=42;model%residual_threshold=.15_dp;reference=model
 call reference%fit(csr_from_dense(a),y,w)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call model%fit(x,y,w);score=model%score(x,y,w);prediction=model%predict_matrix(x)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC RANSAC preserves complete IEEE status');call ieee_set_status(status)
 call require(all(model%coef_matrix_==reference%coef_matrix_),'CSC RANSAC matches converted CSR coefficients')
 call require(all(model%inlier_mask_.eqv.reference%inlier_mask_).and.model%n_trials_==reference%n_trials_,'CSC RANSAC consensus and trials')
 call require(all(prediction==reference%predict_matrix(csr_from_dense(a))),'CSC RANSAC joint predictions')
 call require(score==reference%score(csr_from_dense(a),y,w),'CSC RANSAC joint weighted score')
 saved=model%coef_matrix_;call selector%fit(x,y,model,sample_weight=w)
 select type(child=>selector%estimator_)
 type is(ransac_regressor)
  call require(all(child%coef_matrix_==saved),'CSC RANSAC selector constructor clone')
 end select
 call require(all(model%coef_matrix_==saved),'CSC RANSAC fitted prototype unchanged')
 single=model;call single%fit(x,y(:,1),2._dp);call single%fit(x,y(:,:1),2._dp)
 call require(single%n_targets_==1.and.single%matrix_target_,'CSC RANSAC vector and column scalar-weight routes')
 single=ransac_regressor();single%residual_threshold=.15_dp
 x%data=[x%data,ieee_value(0._dp,ieee_quiet_nan)];x%indices=[x%indices,1]
 call single%fit(x,y(:,1));call require(ieee_is_nan(x%data(size(x%data))),'CSC RANSAC fit prunes inactive NaN without mutation')
 big%n_rows=50000;big%n_cols=50000;allocate(big%indptr(50001),big%indices(1),big%data(1))
 big%indptr=1;big%indptr(50001)=2;big%indices=50000;big%data=8
 allocate(large_y(50000));large_y=0;large_y(50000)=1
 call large%set_min_samples(2);large%max_trials=1;large%fit_intercept=.false.;large%residual_threshold=.1_dp
 call large%fit(big,large_y)
 call require(size(large%coef_)==50000.and.size(large%inlier_mask_)==50000,'50000-square CSC RANSAC fit without dense design')
 print *,'CSC RANSAC: joint/scalar/column fits, weights, predictions, clones, IEEE and large sparse lifecycle: PASS'
end program
