program test_coordinate_cv_splits
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net_cv,lasso_cv,elastic_net
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_sgd_clone,only:reset_sgd_fit
 use,intrinsic::ieee_exceptions
 implicit none
 type(elastic_net_cv)::model,rows,columns,one
 type(lasso_cv)::lasso
 type(elastic_net)::refit
 type(select_from_model)::selector
 type(ieee_status_type)::status
 real(dp)::x(18,4),y(18),w(18),mse
 real(dp),allocatable::prediction(:),saved(:)
 logical::before(size(ieee_all)),after(size(ieee_all))
 integer::i,f,a
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(real(2*i,dp)),sin(real(3*i,dp)),cos(real(i,dp))]
 end do
 y=2+3*x(:,1)-2*x(:,3);w=1+mod([(i,i=1,18)],3)
 allocate(model%splits(2));model%cv=99
 model%splits(1)%train=[1,1,4,8,5,5,11,9,14];model%splits(1)%test=[17,15,17,18]
 model%splits(2)%train=[18,17,13,12,11,9,8,8,3];model%splits(2)%test=[1,4,6]
 model%alphas=[.2_dp,.01_dp,.05_dp];model%l1_ratios=[.5_dp,1._dp];model%tol=1.e-10_dp
 rows=model;columns=model
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,before);call model%fit(x,y,w);call ieee_get_flag(ieee_all,after)
 call require(all(before.eqv.after),'custom splits preserve IEEE flags');call ieee_set_status(status)
 call rows%fit(csr_from_dense(x),y,w);call columns%fit(csc_from_csr(csr_from_dense(x)),reshape(y,[18,1]),w)
 call require(all(shape(model%mse_path_)==[3,2,2]),'custom split count overrides integer cv')
 call require(maxval(abs(model%mse_path_-rows%mse_path_))<1.e-8_dp,'custom CSR fold scores')
 call require(maxval(abs(model%mse_path_-columns%mse_path_))<1.e-8_dp,'custom CSC fold scores')
 do f=1,2
  do a=1,3
   refit=elastic_net();refit%alpha=model%alphas_(a,1);refit%l1_ratio=.5_dp;refit%tol=model%tol
   call refit%fit(x(model%splits(f)%train,:),y(model%splits(f)%train),w(model%splits(f)%train))
   prediction=refit%predict(x(model%splits(f)%test,:))
   mse=sum(w(model%splits(f)%test)*(prediction-y(model%splits(f)%test))**2)/sum(w(model%splits(f)%test))
   call require(abs(mse-model%mse_path_(a,f,1))<1.e-7_dp,'custom folds retain repeated training and validation rows')
  end do
 end do
 saved=model%coef_;call selector%fit(x,y,model,sample_weight=w)
 select type(child=>selector%estimator_)
 type is(elastic_net_cv)
  call require(all(child%splits(1)%train==model%splits(1)%train),'selector clone retains custom splits')
  call require(all(child%coef_==saved),'selector fits identical custom folds')
 end select
 call reset_sgd_fit(model)
 call require(all(model%splits(1)%test==[17,15,17,18]),'clone reset retains constructor split indices')
 one=rows;deallocate(one%splits);allocate(one%splits(1));one%splits(1)=rows%splits(1);call one%fit(x,y,w)
 call require(size(one%mse_path_,2)==1,'single custom split supported')
 deallocate(one%splits);one%cv=3;call one%fit(x,y,w)
 call require(size(one%mse_path_,2)==3,'refit can return to default KFold')
 lasso%splits=rows%splits;lasso%alphas=rows%alphas;lasso%cv=99;call lasso%fit(csr_from_dense(x),y,w)
 call require(lasso%l1_ratio_==1.and.size(lasso%mse_path_,2)==2,'LassoCV inherits custom split controller')
 print *,'Coordinate CV splits: order, repeats, single/unequal folds, sparse, weighted, clones and IEEE: PASS'
end program
