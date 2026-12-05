program test_glm_loss_scores
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:tweedie_regressor,poisson_regressor
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(tweedie_regressor)::model
 type(poisson_regressor)::counts,large
 type(csc_matrix)::columns,big
 real(dp)::training(4,2),target(4),x(6,2),y(6),w(6),value,reference,one_x(1,2)
 real(dp),allocatable::big_y(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 training=0;target=1.3_dp;x=0;x(:,1)=[-2._dp,-1._dp,.2_dp,.5_dp,1._dp,2._dp];y=[-1._dp,0._dp,1._dp,2._dp,3._dp,4._dp];w=1
 model%power=-2;model%link='identity';call model%fit(training,target);model%coef_=[1._dp,0._dp];model%intercept_=0
 columns=csc_from_dense(x)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 reference=model%score(x,y);value=model%score(columns,y,2._dp)
 call require(ieee_is_finite(value).and.value==reference,'negative identity predictions use Source loss scoring')
 call require(model%score(csr_from_dense(x),reshape(y,[6,1]),-2._dp)==reference,'CSR scalar/column score weights')
 call require(model%score(x,reshape(y,[6,1]),2._dp)==reference,'dense scalar/column score weights')
 model%power=3;model%link='log';call require(model%score(columns,reshape(y,[6,1]),2._dp)==reference,'score uses fitted loss settings')
 value=model%score(columns,y,ieee_value(0._dp,ieee_quiet_nan));call require(ieee_is_nan(value),'scalar NaN score weights follow Source scalar expansion')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'GLM scores preserve full IEEE state');call ieee_set_status(status)
 model=tweedie_regressor();model%power=-2;model%link='log';call model%fit(training,target);model%coef_=[1._dp,0._dp];model%intercept_=0
 value=model%score(x,-abs(y));call require(ieee_is_nan(value),'log link with negative null target mean follows Source NaN')
 model=tweedie_regressor();model%power=0;model%link='log';call model%fit(training,target);model%coef_=[1._dp,0._dp];model%intercept_=0
 one_x(1,:)=[.1_dp,0._dp];value=model%score(one_x,[.5_dp],-2._dp)
 call require(.not.ieee_is_finite(value).and.value>0,'negative weights preserve Source signed-zero null deviance')
 call counts%fit(training,target);counts%coef_=[1._dp,0._dp];counts%intercept_=0;x(:,1)=1000
 value=counts%score(x,abs(y));call require(.not.ieee_is_finite(value),'score uses unbounded raw loss without predict overflow guard')
 big%n_rows=50000;big%n_cols=50000;allocate(big%indptr(50001),big%indices(1),big%data(1));big%indptr=1;big%indptr(50001)=2;big%indices=50000;big%data=8
 call large%fit(training,target);large%coef_=spread(0._dp,1,50000);large%intercept_=0;large%n_features_in_=50000
 allocate(big_y(50000));big_y=[(real(1+mod(i,2),dp),i=1,50000)]
 value=large%score(big,big_y,2._dp);call require(ieee_is_finite(value),'50000-square CSC GLM loss score without dense design')
 print *,'GLM loss scores: signed domains, raw overflow, fitted loss, scalar/column weights, IEEE and large sparse lifecycle: PASS'
end program
