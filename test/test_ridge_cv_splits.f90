program test_ridge_cv_splits
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv,index_split,kfold
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(ridge_cv)::model,regular
  type(kfold)::kf
  real(dp)::x(12,2),y(12),w(12)
  integer::i
  do i=1,12
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=2*x(i,1)-x(i,2)+cos(real(i,dp));w(i)=real(i,dp)/4
  enddo
  kf%n_splits=3;model%splits=kf%split(12);regular%cv=3
  call model%fit(x,y,w);call regular%fit(x,y,w)
  call require(model%alpha_==regular%alpha_.and.all(model%cv_scores_==regular%cv_scores_),'explicit KFold matches integer CV')
  deallocate(model%splits);allocate(model%splits(1))
  model%splits(1)%train=[8,2,2,7,4,1];model%splits(1)%test=[3,3,9,2]
  model%scoring='neg_mean_absolute_percentage_error'
  call model%fit(x,y,sample_weight=2._dp)
  call require(model%alpha_>0.and.size(model%cv_scores_)==3,'single split, ordered repeats and overlapping indices')
  deallocate(model%splits);allocate(model%splits(2))
  model%splits(1)%train=[integer::];model%splits(1)%test=[1,2]
  model%splits(2)%train=[1,2,3,4,5,6];model%splits(2)%test=[7,8,9]
  call model%fit(x,y)
  call require(ieee_is_nan(model%best_score_),'partial empty training fold produces NaN candidates and final refit')
  deallocate(model%splits);model%scoring='auto'
  call model%fit(x,y)
  call require(.not.ieee_is_nan(model%best_score_),'clearing explicit splits restores default LOO')
  print *,'RidgeCV explicit split ordering, weights, partial failures and restored LOO native passed'
end program
