program test_csc_glm
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:tweedie_regressor,poisson_regressor,gamma_regressor
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use sklearn_glm_lbfgs,only:glm_raw_prediction,glm_loss_gradient
 use sklearn_glm_newton,only:glm_gradient_hessian
 use,intrinsic::ieee_exceptions
 implicit none
 type(poisson_regressor)::model,rows,large
 type(gamma_regressor)::positive
 type(tweedie_regressor)::general
 type(csc_matrix)::x,big
 real(dp)::a(31,3),y(31),w(31),point(4),raw(31),g(4),h(4,4),loss,score
 real(dp),allocatable::large_y(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all)),warning
 integer::i
 do i=1,31
  a(i,:)=[sin(real(i,dp)),cos(real(i,dp)),sin(real(2*i,dp))]*.2_dp
 end do
 y=exp(.3_dp+.4_dp*a(:,1)-.2_dp*a(:,2));w=1;w(::7)=0;x=csc_from_dense(a)
 model%tol=1.e-9_dp;rows=model;call rows%fit(csr_from_dense(a),y,w)
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call model%fit(x,reshape(y,[31,1]),w);score=model%score(x,y,w)
 point=[model%coef_,model%intercept_];call glm_raw_prediction(point,raw,columns=x)
 call glm_loss_gradient(point,y,w,1._dp,'log',model%alpha,loss,g,columns=x)
 call glm_gradient_hessian(point,raw,y,w,1._dp,'log',model%alpha,g,h,warning,columns=x)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC GLM kernels and APIs preserve complete IEEE status');call ieee_set_status(status)
 call require(maxval(abs(model%coef_-rows%coef_))<1.e-7_dp,'CSC Poisson matches CSR model')
 call require(model%power_==1.and.model%link_=='log','CSC Poisson enforces family settings')
 positive%solver='newton-cholesky';positive%tol=1.e-9_dp;call positive%fit(x,y,2._dp)
 call require(positive%power_==2.and.positive%converged_,'CSC Gamma Newton solve')
 general%power=1.5_dp;general%solver='newton-cholesky';call general%fit(x,reshape(y,[31,1]),2._dp)
 call require(general%power_==1.5_dp.and.general%link_=='log','CSC Tweedie scalar/column fit')
 general%warm_start=.true.;general%solver='lbfgs';call general%fit(x,y)
 call require(all(general%predict(x)>0),'CSC GLM warm solver switch')
 big%n_rows=50000;big%n_cols=50000;allocate(big%indptr(50001),big%indices(1),big%data(1))
 big%indptr=1;big%indptr(50001)=2;big%indices=50000;big%data=8;allocate(large_y(50000));large_y=1;large_y(50000)=2
 large%fit_intercept=.false.;large%max_iter=1;call large%fit(big,large_y)
 call require(size(large%coef_)==50000.and.all(large%predict(big)>0),'50000-square CSC GLM without dense design/Hessian')
 print *,'CSC GLM: direct kernels, Poisson/Gamma/Tweedie, two solvers, weights, warm states, IEEE and large lifecycle: PASS'
end program
