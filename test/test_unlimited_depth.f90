program test_unlimited_depth
 use sklearn,only:dp,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor,random_forest_classifier,random_forest_regressor,extra_trees_classifier,extra_trees_regressor,unlimited_tree_depth
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_common,only:require
 implicit none
 class(*),allocatable::m
 type(parameter_set)::ps
 real(dp)::x(257,1),y(257)
 integer::yc(257),kind,i
 do i=1,257
  x(i,1)=real(i-1,dp);yc(i)=mod(i,2);y(i)=real(yc(i),dp)
 end do
 allocate(ps%items(1));ps%items(1)%name='max_depth'
 do kind=0,7
  select case(kind)
  case(0);allocate(decision_tree_classifier::m)
  case(1);allocate(extra_tree_classifier::m)
  case(2);allocate(decision_tree_regressor::m)
  case(3);allocate(extra_tree_regressor::m)
  case(4);allocate(random_forest_classifier::m)
  case(5);allocate(extra_trees_classifier::m)
  case(6);allocate(random_forest_regressor::m)
  case(7);allocate(extra_trees_regressor::m)
  end select
  call depth_is(unlimited_tree_depth)
  ps%items(1)%value=param(100);call set_search_params(m,ps);call depth_is(100)
  ps%items(1)%value=param();call set_search_params(m,ps);call depth_is(unlimited_tree_depth)
  call reset_search_clone(m);call depth_is(unlimited_tree_depth)
  select type(model=>m)
  class is(decision_tree_classifier)
   call model%fit(x,yc)
   if(kind==0)call require(model%get_depth()==256,'default CART classification is not truncated at 100')
   call require(all(model%predict(x)==yc),'default full classifier fits alternating labels')
  class is(decision_tree_regressor)
   call model%fit(x,y)
   if(kind==2)call require(model%get_depth()==256,'default CART regression is not truncated at 100')
   call require(all(model%predict(x)==y),'default full regression fits alternating values')
  class is(random_forest_classifier)
   model%n_estimators=1;call model%set_bootstrap(.false.);call model%fit(x,yc)
   if(kind==4)call require(model%estimators_(1)%get_depth()==256,'default random forest classifier is not truncated')
   call require(model%estimators_(1)%max_depth==unlimited_tree_depth,'classifier component inherits unlimited depth')
  class is(random_forest_regressor)
   model%n_estimators=1;call model%set_bootstrap(.false.);call model%fit(x,y)
   if(kind==6)call require(model%estimators_(1)%get_depth()==256,'default random forest regressor is not truncated')
   call require(model%estimators_(1)%max_depth==unlimited_tree_depth,'regressor component inherits unlimited depth')
  end select
  deallocate(m)
 end do
 print *,'Unbounded tree/forest defaults and typed None: PASS'
contains
 subroutine depth_is(expected)
  integer,intent(in)::expected
  select type(model=>m)
  class is(decision_tree_classifier);call require(model%max_depth==expected,'classifier depth default/typed value')
  class is(decision_tree_regressor);call require(model%max_depth==expected,'regressor depth default/typed value')
  class is(random_forest_classifier);call require(model%max_depth==expected,'forest classifier depth default/typed value')
  class is(random_forest_regressor);call require(model%max_depth==expected,'forest regressor depth default/typed value')
  end select
 end subroutine
end program
