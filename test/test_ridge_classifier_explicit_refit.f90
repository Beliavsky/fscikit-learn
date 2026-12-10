program test_ridge_classifier_explicit_refit
 use sklearn_common,only:dp,require
 use sklearn_ridge_classification,only:ridge_classifier_cv
 use sklearn_resampling,only:index_split
 implicit none
 type(ridge_classifier_cv)::model
 real(dp),allocatable::x(:,:),expected(:)
 integer::i,y(8),column_y(8,1)
 allocate(x(8,100000),expected(100000));x=0;expected=0
 do i=1,8
  x(i,i)=1;y(i)=mod(i,2)
  expected(i)=real(2*y(i)-1,dp)/(1+.1_dp/2)
 enddo
 column_y(:,1)=y
 model%cv=4;model%alphas=[.1_dp,1._dp,10._dp]
 call model%fit(x,y,2._dp)
 call check_selected()
 allocate(model%splits(2));model%cv=0
 model%splits(1)%train=[1,2,3,4];model%splits(1)%test=[5,6,7,8]
 model%splits(2)%train=[5,6,7,8];model%splits(2)%test=[1,2,3,4]
 call model%fit(x,column_y,spread(2._dp,1,8))
 call check_selected()
 print *,'Wide classifier explicit folds and plans match analytic weighted refits without preliminary SVD'
contains
 subroutine check_selected()
  call require(all(abs(model%cv_scores_-.5_dp)<1.e-14_dp),'independent held-out orthogonal-feature accuracy')
  call require(model%alpha_==.1_dp,'first best alpha in exact fold-score tie')
  call require(maxval(abs(model%coef_(1,:)-expected))<1.e-11_dp,'analytic weighted orthogonal-feature selected refit')
  call require(maxval(abs(model%intercept_))<1.e-12_dp,'balanced orthogonal-feature intercept')
  call require(model%score(x,y)==1,'selected wide model predicts training labels')
  call require(model%rank_==0,'explicit refit uses native Ridge rank sentinel')
 end subroutine
end program
