program test_callable_classifiers
 use sklearn,only:dp,svc,nu_svc,csr_matrix,csr_from_dense
 use sklearn_common,only:require
 use sklearn_nu_classification,only:reset_nu_svc_fit
 use sklearn_libsvm_sparse,only:sparse_inner,svm_sorted
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(svc)::c,pre,copy
 type(nu_svc)::nu,npre,ncopy
 type(one_vs_rest_classifier)::ovr
 type(calibrated_classifier_cv)::calibration
 type(csr_matrix)::sx,sq,wide,wq
 real(dp)::x(36,3),query(7,3),weights(36)
 real(dp),allocatable::gram(:,:),qgram(:,:),actual(:,:),wanted(:,:)
 integer::y(36),i,j,calls,stage
 character(32)::mode
 do i=1,36
  y(i)=mod(i,3)*7-7
  x(i,:)=[real(mod(i,3),dp),sin(real(i,dp)),cos(real(i,dp))]
 end do
 query=x([2,5,9,13,18,24,31],:)+.03_dp;weights=1;weights([1,8])=0
 stage=0;calls=0;gram=matrix(x,x);qgram=matrix(query,x);calls=0
 sx=csr_from_dense(x);sq=csr_from_dense(query)
 c%kernel='callable';c%kernel_function=>matrix;c%sparse_kernel_function=>sparse_matrix
 nu%kernel='callable';nu%kernel_function=>matrix;nu%sparse_kernel_function=>sparse_matrix;nu%nu=.2_dp
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('svc_missing_dense');nullify(c%kernel_function);call c%fit(x,y)
 case('svc_missing_csr');nullify(c%sparse_kernel_function);call c%fit(sx,y)
 case('svc_shape_fit');stage=1;call c%fit(x,y)
 case('svc_shape_query');call c%fit(x,y);stage=1;actual=c%decision_function(query)
 case('svc_nan_fit');stage=2;call c%fit(sx,y)
 case('svc_nan_query');call c%fit(sx,y);stage=2;actual=c%decision_function(sq)
 case('nu_missing_dense');nullify(nu%kernel_function);call nu%fit(x,y)
 case('nu_missing_csr');nullify(nu%sparse_kernel_function);call nu%fit(sx,y)
 case('nu_shape_fit');stage=1;call nu%fit(x,y)
 case('nu_shape_query');call nu%fit(x,y);stage=1;actual=nu%decision_function(query)
 case('nu_nan_fit');stage=2;call nu%fit(sx,y)
 case('nu_nan_query');call nu%fit(sx,y);stage=2;actual=nu%decision_function(sq)
 end select
 pre%kernel='precomputed';c%probability=.true.;pre%probability=.true.
 c%random_state=17;pre%random_state=17;c%tol=1.e-6_dp;pre%tol=c%tol
 call c%fit(x,y,weights,class_weight=[.7_dp,1.3_dp,1.1_dp])
 call require(calls==1,'classifier callback evaluates the full training design once')
 call pre%fit(gram,y,weights,class_weight=[.7_dp,1.3_dp,1.1_dp])
 actual=c%predict_proba(query);wanted=pre%predict_proba(qgram)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'SVC callback probability equals precomputed')
 call require(maxval(abs(c%probA_-pre%probA_))<1.e-12_dp.and.maxval(abs(c%probB_-pre%probB_))<1.e-12_dp,'callback sigmoid state')
 call require(c%gamma_==0.and.size(c%support_vectors_)==0,'SVC callable metadata')
 copy=c;actual=copy%predict_proba(query)
 call require(all(actual==wanted),'SVC assignment preserves callback and training design')
 copy%break_ties=.true.;pre%break_ties=.true.
 call require(all(copy%predict(query)==pre%predict(qgram)),'callable SVC OVR tie-breaking route')
 copy%break_ties=.false.;pre%break_ties=.false.
 call c%fit(sx,y,weights,class_weight=[.7_dp,1.3_dp,1.1_dp]);actual=c%predict_proba(sq)
 call require(maxval(abs(actual-wanted))<1.e-10_dp,'SVC CSR callback probability')
 actual=c%predict_proba(query)
 call require(maxval(abs(actual-wanted))<1.e-10_dp,'SVC dense-to-CSR callback bridge')
 call require(abs(c%score(sq,y(:7),[(real(i,dp),i=1,7)])-sum([(real(i,dp),i=1,7)]*merge(1._dp,0._dp,c%predict(sq)==y(:7)))/28)<1.e-14_dp,'callback weighted score')
 npre%kernel='precomputed';npre%nu=.2_dp;nu%tol=1.e-6_dp;npre%tol=nu%tol
 nu%probability=.true.;npre%probability=.true.;nu%random_state=17;npre%random_state=17
 call nu%fit(sx,y,weights);call npre%fit(gram,y,weights)
 actual=nu%predict_log_proba(sq);wanted=npre%predict_log_proba(qgram)
 call require(maxval(abs(actual-wanted))<1.e-10_dp,'NuSVC CSR callback log probabilities')
 ncopy=nu;call reset_nu_svc_fit(ncopy)
 call require(associated(ncopy%kernel_function).and.associated(ncopy%sparse_kernel_function),'NuSVC reset preserves callbacks')
 call require(.not.allocated(ncopy%n_iter_),'NuSVC reset drops fitted state')
 call ncopy%fit(x,y,weights);actual=ncopy%predict_log_proba(query)
 call require(maxval(abs(actual-wanted))<1.e-10_dp,'NuSVC reset and refit')
 wide=sx;wide%n_cols=50000000;wq=sq;wq%n_cols=50000000
 do i=1,wide%n_rows
  j=wide%indptr(i)
  if(wide%indptr(i+1)-j<2)cycle
  wide%indices(j:j+1)=wide%indices([j+1,j]);wide%data(j:j+1)=wide%data([j+1,j])
 end do
 call nu%fit(wide,y,weights);actual=nu%predict_log_proba(wq)
 call require(maxval(abs(actual-wanted))<1.e-10_dp,'wide NuSVC callback')
 call require(all(nu%x_fit_csr_%indices==wide%indices).and.all(nu%x_fit_csr_%data==wide%data),'callback preserves original CSR nodes')
 call c%fit(wide,y,weights);actual=c%predict_proba(wq)
 call require(c%n_features_in_==50000000.and..not.allocated(c%x_fit_),'wide SVC design remains sparse')
 call require(maxval(abs(sum(actual,dim=2)-1))<1.e-12_dp,'wide SVC callback probabilities normalize')
 c%max_iter=0;call c%fit(sx,y)
 call require(size(c%dual_coef_,1)==2.and.size(c%dual_coef_,2)==0,'callable CSR uses dense LIBSVM empty dual shape')
 c%break_ties=.true.
 call require(all(c%predict(sq)==minval(y)),'initialization-only callable SVC breaks ties by first class')
 c%break_ties=.false.
 c%kernel='rbf';call c%fit(sx,y)
 call require(size(c%dual_coef_,1)==1,'named CSR refit restores sparse empty dual shape')
 nu%probability=.false.;call ovr%fit(sx,y,nu,weights);actual=ovr%decision_function(sq)
 call require(size(actual,2)==3,'callable NuSVC CSR multiclass wrapper')
 calibration%cv=3;calibration%method='isotonic';call calibration%fit(sx,y,nu,weights)
 actual=calibration%predict_proba(sq)
 call require(maxval(abs(sum(actual,dim=2)-1))<1.e-12_dp,'callable NuSVC CSR calibration wrapper')
 call ovr%fit(sx,y,copy,weights);actual=ovr%predict_proba(sq)
 call require(maxval(abs(sum(actual,dim=2)-1))<1.e-12_dp,'callable SVC CSR multiclass wrapper')
 call calibration%fit(sx,y,copy,weights);actual=calibration%predict_proba(sq)
 call require(maxval(abs(sum(actual,dim=2)-1))<1.e-12_dp,'callable SVC CSR calibration wrapper')
 print *,'Callable SVC/NuSVC dense/CSR lifecycle and composition: PASS'
contains
 function matrix(a,b)result(k)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::k(:,:)
  integer::i,j
  calls=calls+1;allocate(k(size(a,1),size(b,1)))
  do j=1,size(b,1)
   do i=1,size(a,1)
    k(i,j)=exp(-.4_dp*sum((a(i,:)-b(j,:))**2))
   end do
  end do
  if(stage==1)k=k(:,:size(k,2)-1)
  if(stage==2)k(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 function sparse_matrix(a,b)result(k)
  type(csr_matrix),intent(in)::a,b
  type(csr_matrix)::aa,bb
  real(dp),allocatable::k(:,:)
  integer::i,j
  calls=calls+1;aa=svm_sorted(a);bb=svm_sorted(b);allocate(k(a%n_rows,b%n_rows))
  do j=1,b%n_rows
   do i=1,a%n_rows
    k(i,j)=exp(-.4_dp*sparse_inner(aa,i,bb,j,.true.))
   end do
  end do
  if(stage==1)k=k(:,:size(k,2)-1)
  if(stage==2)k(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
end program
