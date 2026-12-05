program test_csc_huber
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:huber_regressor
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use sklearn_model_selection_features,only:select_from_model
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(huber_regressor)::model,reference,large
 type(csc_matrix)::x,big
 type(select_from_model)::selector
 type(ieee_status_type)::status
 real(dp)::a(41,2),y(41),w(41),score
 real(dp),allocatable::saved(:),large_y(:)
 logical::before(size(ieee_all)),after(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 do i=1,41
  a(i,:)=[sin(real(i,dp)),cos(real(2*i,dp))]
 end do
 y=1.5_dp*a(:,1)-.6_dp*a(:,2)+.3_dp+.03_dp*sin(real([(i,i=1,41)],dp)*3);w=1;y(::7)=y(::7)+5;x=csc_from_dense(a)
 model%epsilon=1.8_dp;model%alpha=.01_dp;model%max_iter=200;reference=model
 call reference%fit(csr_from_dense(a),y,w)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,h0)
 call model%fit(x,reshape(y,[41,1]),w);score=model%score(x,reshape(y,[41,1]),w)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(before.eqv.after).and.all(h0.eqv.h1),'CSC Huber preserves complete IEEE status');call ieee_set_status(status)
 call require(all(model%coef_==reference%coef_).and.model%scale_==reference%scale_,'CSC Huber fits same converted CSR objective')
 call require(all(model%predict(x)==reference%predict(csr_from_dense(a))),'CSC Huber prediction matches CSR')
 call require(score==reference%score(csr_from_dense(a),y,w),'CSC Huber weighted column score')
 saved=model%coef_;call selector%fit(x,y,model,sample_weight=w)
 select type(child=>selector%estimator_)
 type is(huber_regressor)
  call require(all(child%coef_==saved),'CSC selector clone fits Huber coefficients')
 end select
 call require(all(model%coef_==saved),'CSC Huber fitted prototype unchanged')
 model%warm_start=.true.;model%fit_intercept=.false.;call model%fit(x,y,2._dp)
 call model%fit(x,reshape(y,[41,1]),2._dp)
 call require(model%intercept_==0.and.model%scale_>0,'CSC Huber scalar weights and warm intercept convention')
 model=huber_regressor();model%max_iter=1
 x%data=[x%data,ieee_value(0._dp,ieee_quiet_nan)];x%indices=[x%indices,1]
 call model%fit(x,y)
 call require(ieee_is_nan(x%data(size(x%data))),'CSC Huber fit prunes inactive capacity without modifying caller')
 big%n_rows=50000;big%n_cols=50000;allocate(big%indptr(50001),big%indices(1),big%data(1))
 big%indptr=1;big%indptr(50001)=2;big%indices=50000;big%data=8
 allocate(large_y(50000));large_y=0;large_y(50000)=1;large%max_iter=1;large%fit_intercept=.false.
 call large%fit(big,large_y)
 call require(size(large%coef_)==50000.and.large%scale_>0,'50000-square CSC Huber fit without dense design')
 print *,'CSC Huber: fits, scores, scalar/vector weights, warm starts, clones, IEEE and large sparse lifecycle: PASS'
end program
