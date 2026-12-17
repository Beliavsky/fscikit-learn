program test_theil_storage
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_pipeline,only:pipeline
 use sklearn_metrics,only:r2_score
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(theil_sen_regressor)::vector,column
 type(legacy_random_state)::a,b
 type(csr_matrix)::csr,saved
 type(csc_matrix)::csc
 type(pipeline)::chain
 real(dp)::x(18,2),y(18),w(18),discard
 real(dp),allocatable::pred(:),matrix(:,:)
 character(40)::mode
 integer::i
 call get_command_argument(1,mode)
 do i=1,18
  x(i,:)=[sin(real(i,dp)),real(i,dp)/7];y(i)=.8_dp+x(i,1)-.3_dp*x(i,2);w(i)=real(mod(i,4),dp)
 enddo
 y(2)=y(2)+4;vector%random_state=42;vector%max_subpopulation=13;column=vector
 call vector%fit(x,y);call column%fit(x,reshape(y,[18,1]))
 call require(all(vector%coef_==column%coef_).and.vector%intercept_==column%intercept_,'column target uses TheilSen fit')
 call require(.not.column%matrix_target_.and.column%n_targets_==1,'column fit retains vector prediction rank')
 call a%seed(7);discard=a%normal();b=a
 call vector%fit(x,y,random_state=a);call column%fit(x,reshape(y,[18,1]),random_state=b)
 call require(all(vector%subsets_==column%subsets_).and.all(vector%coef_==column%coef_),'column fit borrows stream without reseeding')
 do i=1,16
  call require(a%raw_uint32()==b%raw_uint32(),'vector and column fits consume identical draws')
 enddo
 csr=csr_from_dense(x);csc=csc_from_dense(x);saved=csr
 pred=column%predict(x)
 call require(maxval(abs(column%predict(csr)-pred))<1.e-13_dp,'CSR prediction after dense column fit')
 call require(maxval(abs(column%predict(csc)-pred))<1.e-13_dp,'CSC prediction after dense column fit')
 call require(all(csr%data==saved%data).and.all(csr%indices==saved%indices).and.all(csr%indptr==saved%indptr), &
  'queries preserve compressed caller buffers')
 call require(abs(column%score(x,y,w)-r2_score(y,pred,sample_weight=w))<1.e-14_dp,'dense weighted score')
 call require(abs(column%score(csr,y,w)-column%score(csc,reshape(y,[18,1]),w))<1.e-13_dp,'sparse weighted column score')
 call require(abs(column%score(x,reshape(y,[18,1]))-column%score(csr,y))<1.e-13_dp,'unweighted column score')
 allocate(chain%steps(1));chain%steps(1)%name='model';allocate(chain%steps(1)%model,source=column)
 call chain%fit(x,reshape(y,[18,1]));matrix=chain%predict_matrix(csr)
 call require(all(shape(matrix)==[18,1]),'pipeline column response wrapper')
 call require(maxval(abs(matrix(:,1)-chain%predict(csc_to_csr())))<1.e-13_dp,'pipeline compressed vector response')
 if(mode=='joint_fit')call column%fit(x,spread(y,2,2))
 if(mode=='joint_score')discard=column%score(csr,spread(y,2,2))
 if(mode=='weighted_fit')call column%fit(x,reshape(y,[18,1]),w)
 if(mode=='sparse_fit')call column%fit(csr,y)
 if(mode=='nan_csr')then
  csr%data(1)=ieee_value(0._dp,ieee_quiet_nan);pred=column%predict(csr)
 endif
 if(mode=='inf_csc')then
  csc%data(1)=ieee_value(0._dp,ieee_positive_inf);pred=column%predict(csc)
 endif
 if(mode=='nan_tail_csr')then
  csr%data=[csr%data,ieee_value(0._dp,ieee_quiet_nan)];csr%indices=[csr%indices,1];pred=column%predict(csr)
 endif
 if(mode=='inf_tail_csc')then
  csc%data=[csc%data,ieee_value(0._dp,ieee_positive_inf)];csc%indices=[csc%indices,1];pred=column%predict(csc)
 endif
 if(mode=='width')then
  csr%n_cols=3;pred=column%predict(csr)
 endif
 if(mode=='unfitted')then
  column=theil_sen_regressor();pred=column%predict(csc)
 endif
 if(mode=='weights')discard=column%score(csr,y,w(:17))
 print *,'TheilSen column targets, compressed queries and scores: PASS'
contains
 function csc_to_csr()result(value)
  use sklearn_csc,only:csr_from_csc
  type(csr_matrix)::value
  value=csr_from_csc(csc)
 end function
end program
