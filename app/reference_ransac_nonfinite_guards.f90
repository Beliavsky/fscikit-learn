program reference_ransac_nonfinite_guards
 use sklearn,only:dp,ransac_regressor,ridge,csc_matrix,csc_from_csr,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(ransac_regressor)::model
 type(ridge)::base
 type(csc_matrix)::query
 real(dp),allocatable::prediction(:,:),vector(:)
 real(dp)::score
 real(dp)::x(36,3),y(36),w(36)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 do j=1,3
 do i=1,36;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y=2*x(:,1)-x(:,2)+1;w=1;call model%set_min_samples(8)
 if(index(mode,'csc_')>0)then
 if(index(mode,'ridge_')==1)allocate(model%base_estimator,source=base)
 call model%fit(x,y)
 query=csc_from_csr(csr_from_dense(x))
 query%data=[query%data,ieee_value(0._dp,ieee_quiet_nan)]
 query%indices=[query%indices,1]
 if(index(mode,'predict_matrix')>0)then
 prediction=model%predict_matrix(query)
 else if(index(mode,'predict')>0)then
 vector=model%predict(query)
 else if(index(mode,'score_matrix')>0)then
 score=model%score(query,reshape(y,[36,1]))
 else
 score=model%score(query,y)
 endif
 print *,'unexpected query guard acceptance'
 stop
 endif
 select case(trim(mode))
 case('target_nan');y(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y)
 case('weight_nan');w(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,w)
 case('empty_rows');call model%fit(x(:0,:),y(:0))
 case('empty_cols');call model%fit(x(:,:0),y)
 case('length');call model%fit(x(:35,:),y)
 end select
 print *,'unexpected guard acceptance'
end program
