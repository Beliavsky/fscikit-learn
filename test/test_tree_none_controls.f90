program test_tree_none_controls
 use sklearn
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_common,only:require
 implicit none
 class(*),allocatable::model,outer
 type(parameter_set)::ps
 integer::kind,i,wrapped,depth,leaves
 character(64)::prefix
 character(14),parameter::names(3)=[character(14)::'max_depth','max_features','max_leaf_nodes']
 allocate(ps%items(3))
 do kind=0,11
  do wrapped=0,1
   select case(kind)
  case(0);allocate(decision_tree_classifier::model)
  case(1);allocate(extra_tree_classifier::model)
  case(2);allocate(decision_tree_regressor::model)
  case(3);allocate(extra_tree_regressor::model)
  case(4);allocate(random_forest_classifier::model)
  case(5);allocate(extra_trees_classifier::model)
  case(6);allocate(random_forest_regressor::model)
  case(7);allocate(extra_trees_regressor::model)
  case(8);allocate(adaboost_classifier::model)
  case(9);allocate(adaboost_regressor::model)
  case(10);allocate(gradient_boosting_classifier::model)
  case(11);allocate(gradient_boosting_regressor::model)
   end select
   prefix='';if(kind==8.or.kind==9)prefix='estimator__'
   if(wrapped==1)then
    allocate(pipeline::outer)
    select type(p=>outer)
    type is(pipeline)
     allocate(p%steps(1));p%steps(1)%name='model';call move_alloc(model,p%steps(1)%model)
    end select
    call move_alloc(outer,model);prefix='model__'//trim(prefix)
   end if
   do i=1,3
    ps%items(i)%name=trim(prefix)//trim(names(i));ps%items(i)%value=param(2)
   end do
   call set_search_params(model,ps);depth=2;leaves=2;call inspect(model)
   do i=1,3
    ps%items(i)%value=param()
   end do
   call set_search_params(model,ps);depth=unlimited_tree_depth;leaves=0;call inspect(model)
   call reset_search_clone(model);call inspect(model)
   do i=1,3
    ps%items(i)%value=param(2)
   end do
   call set_search_params(model,ps);depth=2;leaves=2;call inspect(model)
   deallocate(model)
  end do
 end do
 print *,'Typed None tree controls, nested AdaBoost/Pipeline and reset: PASS'
contains
 recursive subroutine inspect(value)
  class(*),intent(in)::value
  select type(m=>value)
  type is(pipeline)
   call inspect(m%steps(1)%model)
  class is(decision_tree_classifier)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  class is(decision_tree_regressor)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  class is(random_forest_classifier)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  class is(random_forest_regressor)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  type is(adaboost_classifier)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  type is(adaboost_regressor)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  type is(gradient_boosting_classifier)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  type is(gradient_boosting_regressor)
   call require(m%max_depth==depth.and.m%max_leaf_nodes==leaves,'typed tree depth/leaf limits')
  end select
 end subroutine
end program
