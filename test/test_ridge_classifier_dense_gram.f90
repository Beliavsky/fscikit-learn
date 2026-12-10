program test_ridge_classifier_dense_gram
 use sklearn_common,only:dp,require
 use sklearn_ridge_classification,only:ridge_classifier_cv
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(ridge_classifier_cv)::model
 real(dp),allocatable::x(:,:)
 integer::i,y(8)
 allocate(x(8,100000));x=0
 do i=1,8
  x(i,i)=1;y(i)=mod(i,2)
 enddo
 model%store_cv_results=.true.;call model%fit(x,y)
 call require(all(ieee_is_finite(model%cv_results_)),'large dense stored errors are finite')
 call require(maxval(abs(model%cv_results_-64._dp/49))<1.e-8_dp,'independent eight-point LOO error identity')
 call require(model%score(x,y)==1,'large dense selected model predicts training labels')
 print *,'Dense 8-by-100000 classifier LOO uses bounded Gram storage and matches independent LOO identity'
end program
