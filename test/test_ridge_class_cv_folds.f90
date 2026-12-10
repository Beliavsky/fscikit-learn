program test_ridge_class_cv_folds
  use sklearn_common,only:dp,require
  use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
  use sklearn_fold_splitters,only:kfold,stratified_kfold
  use sklearn_resampling,only:index_split
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(ridge_classifier_cv)::model
  type(ridge_classifier)::refit
  type(stratified_kfold)::stratified
  type(kfold)::plain
  type(index_split),allocatable::folds(:)
  real(dp)::x(24,3),w(24),effective(24),scores(3),score
  real(dp),allocatable::stored(:,:,:)
  integer::y(24),matrix_y(24,2),i,j,a,best
  do i=1,24
    x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
    y(i)=merge(9,-3,mod(i,4)==0);matrix_y(i,:)=[mod(i,2),mod(i/2,2)]
    w(i)=.5_dp+real(i,dp)/24
  enddo
  model%cv=3;model%alphas=[0._dp,.1_dp,10._dp];model%class_weight_balanced=.true.
  call model%fit(x,y,w)
  do i=1,24
    effective(i)=w(i)*real(size(y),dp)/(2*count(y==y(i)))
  enddo
  stratified%n_splits=3;folds=stratified%split(y)
  do a=1,3
    refit%alpha=model%alphas(a);scores(a)=0
    do j=1,3
      call refit%fit(x(folds(j)%train,:),y(folds(j)%train),effective(folds(j)%train))
      scores(a)=scores(a)+refit%score(x(folds(j)%test,:),y(folds(j)%test))/3
    enddo
  enddo
  call require(maxval(abs(scores-model%cv_scores_))<1.e-14_dp,'stratified accuracy CV uses full-data class weights')
  best=maxloc(scores,dim=1)
  call require(model%alpha_==model%alphas(best),'first-best classifier CV alpha')
  refit%alpha=model%alpha_;call refit%fit(x,y,effective)
  call require(maxval(abs(refit%coef_-model%coef_))<1.e-12_dp,'selected classifier full-data refit')
  ! Explicit plans override cv, including cv=0, and keep user order/repeats.
  model%cv=0;model%splits=folds;model%splits(1)%train=[1,1,2,3,5,7,8,9,10,11,12,13]
  call model%fit(x,y,w)
  refit%alpha=model%alpha_;score=0
  do j=1,size(model%splits)
    call refit%fit(x(model%splits(j)%train,:),y(model%splits(j)%train),effective(model%splits(j)%train))
    score=score+refit%score(x(model%splits(j)%test,:),y(model%splits(j)%test))/size(model%splits)
  enddo
  call require(abs(score-model%best_score_)<1.e-14_dp,'explicit repeated classifier split plan')
  deallocate(model%splits);model%cv=3;model%class_weight_balanced=.false.
  call model%fit(x,matrix_y,w);plain%n_splits=3;folds=plain%split(24)
  refit%alpha=model%alpha_;score=0
  do j=1,3
    call refit%fit(x(folds(j)%train,:),matrix_y(folds(j)%train,:),w(folds(j)%train))
    score=score+refit%score(x(folds(j)%test,:),matrix_y(folds(j)%test,:))/3
  enddo
  call require(abs(score-model%best_score_)<1.e-14_dp,'multilabel classifier CV uses plain KFold and subset accuracy')
  model%cv=0;model%alphas=[.1_dp,1._dp,10._dp];model%store_cv_results=.true.
  call model%fit(x,y,w);stored=model%cv_results_
  model%cv=3;model%store_cv_results=.false.;call model%fit(x,y,w)
  call require(all(model%cv_results_==stored),'explicit CV with storage disabled retains old LOO results')
  model%splits=folds;model%splits(1)%train=[integer::]
  call model%fit(x,y,w)
  call require(all(ieee_is_nan(model%cv_scores_)),'partial empty-fold failure yields NaN candidate means')
  print *,'RidgeClassifierCV stratified/plain folds, plans, weights, refits and stored-result lifecycle passed'
end program
