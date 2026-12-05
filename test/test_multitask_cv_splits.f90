program test_multitask_cv_splits
 use sklearn_common,only:dp,require
 use sklearn_multitask,only:multi_task_elastic_net_cv,multi_task_lasso_cv,multi_task_elastic_net
 use sklearn_model_selection_features,only:select_from_model
 use,intrinsic::ieee_exceptions
 implicit none
 type(multi_task_elastic_net_cv)::model,one
 type(multi_task_lasso_cv)::lasso
 type(multi_task_elastic_net)::refit
 type(select_from_model)::selector
 type(ieee_status_type)::status
 real(dp)::x(18,4),y(18,3),mse
 real(dp),allocatable::prediction(:,:),saved(:,:)
 logical::before(size(ieee_all)),after(size(ieee_all)),halt_before(size(ieee_all)),halt_after(size(ieee_all))
 integer::i,f,a
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(real(2*i,dp)),sin(real(3*i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=2+3*x(:,1)-2*x(:,3);y(:,2)=-1+2*x(:,1);y(:,3)=x(:,3)
 allocate(model%splits(2));model%cv=99;model%test_fold=[99]
 model%splits(1)%train=[1,1,4,8,5,5,11,9,14];model%splits(1)%test=[17,15,17,18]
 model%splits(2)%train=[18,17,13,12,11,9,8,8,3];model%splits(2)%test=[1,4,6]
 model%alphas=[.2_dp,.01_dp,.05_dp];model%l1_ratios=[.5_dp,1._dp];model%tol=1.e-10_dp
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,halt_before)
 call model%fit(x,y)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,halt_after)
 call require(all(before.eqv.after).and.all(halt_before.eqv.halt_after),'multi-task CV preserves complete IEEE status')
 call ieee_set_status(status)
 call require(all(shape(model%mse_path_)==[3,2,2]),'multi-task custom split count overrides integer cv and fold map')
 call require(all(model%fold_test_sizes_==[4,3]).and.all(model%fold_labels_==[0,1]),'multi-task custom fold diagnostics')
 do f=1,2
  do a=1,3
   refit=multi_task_elastic_net();refit%alpha=model%alphas_(a,1);refit%l1_ratio=.5_dp;refit%tol=model%tol
   call refit%fit(x(model%splits(f)%train,:),y(model%splits(f)%train,:))
   prediction=refit%predict(x(model%splits(f)%test,:))
   mse=sum((prediction-y(model%splits(f)%test,:))**2)/real(3*size(model%splits(f)%test),dp)
   call require(abs(mse-model%mse_path_(a,f,1))<1.e-7_dp,'multi-task repeated-row fold paths match cold solves')
  end do
 end do
 saved=model%coef_;call selector%fit(x,y,model)
 select type(child=>selector%estimator_)
 type is(multi_task_elastic_net_cv)
  call require(all(child%splits(1)%train==model%splits(1)%train),'selector clone retains multi-task splits')
  call require(all(child%coef_==saved),'selector repeats the same multi-task CV fit')
 end select
 call require(all(model%coef_==saved).and.all(model%splits(1)%test==[17,15,17,18]),'multi-task prototype remains unchanged')
 one=model;deallocate(one%splits);allocate(one%splits(1));one%splits(1)=model%splits(1)
 call one%fit(x,y);call require(one%n_splits_==1,'multi-task single validation split')
 deallocate(one%splits,one%test_fold);one%test_fold=[(merge(8,-1,i>14),i=1,18)]
 call one%fit(x,y);call require(one%n_splits_==1.and.all(one%fold_labels_==8),'return to predefined fold map')
 deallocate(one%test_fold);one%cv=3;call one%fit(x,y)
 call require(one%n_splits_==3,'return to default multi-task KFold')
 lasso%splits=model%splits;lasso%alphas=model%alphas;lasso%cv=99;call lasso%fit(x,y)
 call require(lasso%l1_ratio_==1.and.size(lasso%mse_path_,2)==2,'MultiTaskLassoCV inherits explicit splits')
 print *,'Multi-task CV splits: order, repeats, single/unequal folds, maps, clones, matrix targets and IEEE: PASS'
end program
