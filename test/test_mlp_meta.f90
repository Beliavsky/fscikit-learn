program test_mlp_meta
 use sklearn,only:dp,mlp_classifier,mlp_regressor,voting_classifier,voting_estimator,bagging_classifier, &
  stacking_classifier,multi_output_classifier,regressor_chain,transformed_target_regressor,standard_scaler, &
  fixed_threshold_classifier,label_set,select_from_model
 use sklearn_common,only:require
 implicit none
 type(mlp_classifier)::prototype,fresh
 type(mlp_regressor)::regressor
 type(voting_estimator)::bases(2)
 type(voting_classifier)::vote
 type(bagging_classifier)::bag
 type(stacking_classifier)::stack
 type(multi_output_classifier)::multi
 type(regressor_chain)::chain
 type(transformed_target_regressor)::target
 type(standard_scaler)::scaler
 type(fixed_threshold_classifier)::fixed
 type(select_from_model)::selector
 type(label_set)::classes(2)
 real(dp)::x(30,3),yr(30,2)
 integer::yi(30,2),i,j
 real(dp),allocatable::saved(:,:),old(:,:),prob(:,:),meta(:,:)
 integer,allocatable::seeds(:),test(:)
 do i=1,30
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,7),dp)/7]
  yi(i,:)=[mod(i,2),mod(i/3,2)]
 end do
 yr(:,1)=x(:,1)+x(:,3);yr(:,2)=x(:,2)-x(:,3)
 prototype%hidden_layer_sizes=[3];prototype%max_iter=4;prototype%random_state=42
 prototype%solver='sgd';prototype%shuffle=.false.;prototype%warm_start=.true.
 fresh=prototype;call prototype%fit(x,yi(:,1));saved=prototype%predict_proba(x)
 do i=1,2
  bases(i)%name=merge('first ','second',i==1);allocate(bases(i)%estimator,source=prototype)
  classes(i)%values=[0,1]
 end do
 vote%voting='soft';call vote%fit(x,yi(:,1),bases)
 select type(child=>vote%estimators_(1)%estimator)
 type is(mlp_classifier)
  call fresh%fit(x,yi(:,1));prob=child%predict_proba(x)
  call require(all(prob==fresh%predict_proba(x)),'voting excludes warm prototype state')
 class default;call require(.false.,'voting MLP child type')
 end select
 call require(all(saved==prototype%predict_proba(x)),'voting preserves prototype')
 bag%n_estimators=3;bag%warm_start=.true.;bag%random_state=51;bag%max_samples=21
 call bag%fit(x,yi(:,1),prototype);seeds=bag%seeds_
 select type(child=>bag%estimators_(1)%estimator)
 type is(mlp_classifier);old=child%predict_proba(x)
 end select
 bag%n_estimators=5;call bag%fit(x,yi(:,1),prototype)
 call require(all(bag%seeds_(:3)==seeds),'bagging growth preserves member seeds')
 select type(child=>bag%estimators_(1)%estimator)
 type is(mlp_classifier)
  call require(all(old==child%predict_proba(x)),'bagging growth preserves fitted members')
 end select
 stack%cv=3;call stack%fit(x,yi(:,1),bases,final_estimator=prototype)
 meta=stack%training_meta_features_
 do j=1,2
  do i=1,3
   test=stack%cv_splits_(i)%test
   select type(child=>stack%cv_estimators_(i,j)%estimator)
   type is(mlp_classifier)
    prob=child%predict_proba(x(test,:))
    call require(all(prob(:,2)==meta(test,j)),'stacking owns aligned OOF MLP responses')
    call require(child%t_==4*(30-size(test)),'stacking MLP fold starts cold')
   end select
  end do
 end do
 call multi%partial_fit(x(:15,:),yi(:15,:),prototype,classes)
 call multi%partial_fit(x(16:,:),yi(16:,:),classes=classes)
 do j=1,2
  select type(child=>multi%estimators_(j)%estimator_)
  type is(mlp_classifier)
   call require(child%t_==30,'multioutput partial_fit excludes fitted prototype history')
  end select
 end do
 regressor%hidden_layer_sizes=[3];regressor%max_iter=4;regressor%random_state=42;regressor%warm_start=.true.
 call regressor%fit(x,yr(:,1));call chain%fit(x,yr,regressor)
 select type(child=>chain%estimators_(2)%estimator_)
 type is(mlp_regressor)
  call require(child%n_features_in_==4,'regression chain refits MLP on augmented design')
 end select
 allocate(target%regressor,source=regressor);allocate(target%transformer,source=scaler)
 call target%fit(x,yr)
 select type(child=>target%regressor_)
 type is(mlp_regressor)
  call require(child%n_outputs_==2,'target transformation retains joint MLP training')
 class default;call require(.false.,'target transformation MLP joint estimator ownership')
 end select
 fixed%prefit=.true.;call fixed%fit(x,yi(:,1),prototype)
 call require(all(saved==fixed%predict_proba(x)),'threshold prefit preserves trained MLP')
 selector%importance_getter='callback';selector%importance_func=>importance
 call selector%fit(x,yi(:,1),prototype)
 select type(child=>selector%estimator_)
 type is(mlp_classifier)
  call require(child%t_==120,'model selector clones fitted MLP state')
 end select
 call require(all(saved==prototype%predict_proba(x)),'all meta fits preserve caller prototype')
 print *,'MLP meta-estimator state and ownership tests passed'
contains
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.false.
  select type(model)
  type is(mlp_classifier)
   values=reshape(sum(abs(model%layers_(1)%weights),dim=2),[1,model%n_features_in_])
  end select
 end subroutine
end program
