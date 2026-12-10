program test_ridge_class_cv_search
  use sklearn,only:dp,ridge_classifier,ridge_classifier_cv,stratified_kfold
  use sklearn_common,only:require
  use sklearn_search_adapters,only:reset_search_clone,set_search_params
  use sklearn_parameter_space,only:parameter_set,param
  implicit none
  type(ridge_classifier_cv)::model,copy,reference
  type(ridge_classifier)::base,base_copy
  type(stratified_kfold)::splitter
  type(parameter_set)::parameters
  real(dp)::x(24,2)
  integer::y(24),i
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp))];y(i)=merge(9,-3,mod(i,3)==0)
  enddo
  model%store_cv_results=.true.;model%class_weight_balanced=.true.;model%scoring='accuracy'
  call model%fit(x,y)
  model%store_cv_results=.false.;model%cv=3;splitter%n_splits=3;model%splits=splitter%split(y)
  copy=model;call reset_search_clone(copy)
  call require(copy%cv==3.and.copy%scoring=='accuracy'.and.copy%class_weight_balanced.and.allocated(copy%splits),'CV constructor controls survive clone')
  call require(.not.allocated(copy%coef_).and..not.allocated(copy%classes_).and..not.allocated(copy%cv_scores_).and. &
    .not.allocated(copy%cv_results_),'classifier CV clone clears fitted tensors and scores')
  call require(all(copy%splits(1)%train==model%splits(1)%train),'classifier CV clone owns split plan')
  call copy%fit(x,y);call model%fit(x,y)
  call require(copy%alpha_==model%alpha_.and.all(copy%predict(x)==model%predict(x)),'fresh clone refits supplied CV plan')
  call require(.not.allocated(copy%cv_results_).and.allocated(model%cv_results_),'refit retains history only on original instance')
  deallocate(copy%splits);allocate(parameters%items(2))
  parameters%items(1)%name='cv';parameters%items(1)%value=param(2)
  parameters%items(2)%name='scoring';parameters%items(2)%value=param('balanced_accuracy')
  call set_search_params(copy,parameters);call copy%fit(x,y)
  reference%cv=2;reference%class_weight_balanced=.true.;reference%scoring='balanced_accuracy';call reference%fit(x,y)
  call require(all(copy%coef_==reference%coef_).and.copy%alpha_==reference%alpha_,'typed CV parameter search route')
  base%alpha=.3_dp;base%fit_intercept=.false.;call base%fit(x,y)
  base_copy=base;call reset_search_clone(base_copy)
  call require(.not.allocated(base_copy%coef_).and.base_copy%alpha==base%alpha.and. &
    .not.base_copy%fit_intercept,'RidgeClassifier constructor clone')
  print *,'RidgeClassifierCV constructor clones, split plans, typed CV parameters and clean learned state passed'
end program
