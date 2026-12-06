program test_calibration_csr
 use sklearn_common,only:dp,require
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_svm,only:svc,nu_svc
 use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_linear_model,only:logistic_regression
 use sklearn_neighbors,only:kneighbors_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_get_halting_mode
 implicit none
 type(calibrated_classifier_cv)::a,b
 class(*),allocatable::base
 type(csr_matrix)::sx,sq,original
 type(gaussian_nb)::unsupported
 type(svc)::svm
 type(nu_svc)::nu
 type(bernoulli_nb)::binary
 real(dp)::x(48,4),q(9,4),w(48),qw(9),gram(48,48),query_gram(9,48)
 real(dp),allocatable::p(:,:),r(:,:)
 integer::y(48),truth(9),i,family,method,ensemble
 character(32)::mode
 logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),halt_before(size(ieee_all)),halt_after(size(ieee_all))
 do i=1,48
  y(i)=mod(i,3)-7;w(i)=1+real(mod(i,2),dp)/10
  x(i,:)=[real(mod(i,3),dp),abs(sin(real(i,dp))),real(mod(i,5),dp),0._dp]
 end do
 do i=1,9
  q(i,:)=x(2*i,:)+.03_dp;truth(i)=y(2*i);qw(i)=real(i,dp)
 end do
 sx=csr_from_dense(x);sq=csr_from_dense(q);original=sx
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('wide')
  call wide_storage();stop
 case('unsupported');call a%fit(sx,y,unsupported)
 case('invalid_csr');sx%indptr(1)=0;call a%fit(sx,y,svm)
 case('bad_weight');w(1)=-1;call a%fit(sx,y,svm,w)
 case('nonsquare');svm%kernel='precomputed';call a%fit(x,y,svm)
 case('isotonic_nan')
  sx=csr_from_arrays(6,1,[1,3,5,7,9,11,13],[(1,i=1,12)],[(1._dp,i=1,12)])
  a%method='isotonic';a%cv=3;call a%fit(sx,[-7,11,-7,11,-7,11],binary)
 end select
 do family=0,6
  select case(family)
  case(0);allocate(svc::base)
  case(1);allocate(nu_svc::base)
  case(2);allocate(logistic_regression::base)
  case(3);allocate(multinomial_nb::base)
  case(4);allocate(bernoulli_nb::base)
  case(5);allocate(complement_nb::base)
  case(6);allocate(kneighbors_classifier::base)
  end select
  select type(base)
  type is(svc);base%gamma=.4_dp
  type is(nu_svc);base%gamma=.4_dp;base%nu=.1_dp
  class is(logistic_regression);base%solver='lbfgs';base%max_iter=1000;base%tol=1.e-8_dp
  type is(kneighbors_classifier);base%n_neighbors=3
  end select
  do method=0,1
   do ensemble=0,1
    a=calibrated_classifier_cv();a%cv=3;a%ensemble=ensemble==1
    if(method==1)a%method='isotonic'
    b=a;call a%fit(sx,y,base,w);call b%fit(x,y,base,w)
    p=a%predict_proba(sq);r=b%predict_proba(q)
    call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'CSR calibrated probabilities normalize')
    ! Dense/sparse LIBSVM optimizers can choose different equivalent iterates.
    call require(maxval(abs(p-r))<3.e-5_dp,'dense/CSR calibration agree')
    call require(abs(a%score(sq,truth,qw)-sum(qw*merge(1._dp,0._dp,a%predict(sq)==truth))/sum(qw))<1.e-14_dp, &
      'CSR calibration weighted accuracy')
   end do
  end do
  deallocate(base)
 end do
 ! Precomputed fold training must select columns as well as rows.
 gram=matmul(x,transpose(x));query_gram=matmul(q,transpose(x));svm%kernel='precomputed'
 a=calibrated_classifier_cv();a%cv=3;a%method='isotonic';a%ensemble=.false.
 call a%fit(gram,y,svm,w);p=a%predict_proba(query_gram)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'precomputed SVC calibration')
 call require(all(sx%data==original%data).and.all(sx%indices==original%indices).and. &
  all(sx%indptr==original%indptr),'calibration preserves CSR input')
 sx=csr_from_arrays(6,1,[1,3,5,7,9,11,13],[(1,i=1,12)],[(1._dp,i=1,12)])
 a=calibrated_classifier_cv();a%cv=3;call a%fit(sx,[-7,11,-7,11,-7,11],binary)
 call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halt_before)
 p=a%predict_proba(sx)
 call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halt_after)
 call require(all(flags_before.eqv.flags_after).and.all(halt_before.eqv.halt_after),'calibration probability preserves IEEE state')
 call require(all(ieee_is_nan(p)),'sigmoid calibration preserves undefined Bernoulli posteriors')
 call require(all(a%predict(sx)==-7),'undefined calibrated probabilities use first NaN argmax')
 print *,'CSR calibration: seven base families, sigmoid/isotonic, ensembles, weighted score and pairwise folds: PASS'
contains
 subroutine wide_storage()
  type(csr_matrix)::wide
  integer::pointers(13),indices(24),target(12),j
  real(dp)::values(24)
  do j=1,12
   pointers(j)=2*j-1;indices(2*j-1:2*j)=[1,50000000]
   values(2*j-1:2*j)=[real(j,dp)/12,real(mod(j,2),dp)]
   target(j)=merge(-7,11,mod(j,2)==0)
  end do
  pointers(13)=25;wide=csr_from_arrays(12,50000000,pointers,indices,values)
  svm%gamma=.4_dp;nu%gamma=.4_dp;nu%nu=.1_dp
  a=calibrated_classifier_cv();a%cv=3
  call a%fit(wide,target,svm);p=a%predict_proba(wide)
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'wide SVC CSR calibration')
  a%ensemble=.false.;a%method='isotonic';call a%fit(wide,target,nu);p=a%predict_proba(wide)
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'wide NuSVC CSR calibration')
  print *,'Wide CSR calibration: PASS'
 end subroutine
end program
