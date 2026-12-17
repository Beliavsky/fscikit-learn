! sklearn 1.6.1 covariance estimator/composition contracts (BSD-3-Clause).
! Original typed storage and constructor adapters are MIT.
module sklearn_covariance_bridge
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use sklearn_covariance,only:empirical_covariance,shrunk_covariance,ledoit_wolf,oas,graphical_lasso,graphical_lasso_cv
 use sklearn_robust_covariance,only:min_cov_det
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::covariance_leaf,covariance_fitted,covariance_features,fit_covariance_storage,score_covariance_storage
 public::reset_covariance,set_covariance_parameter
contains
 logical function covariance_leaf(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  class is(empirical_covariance);ok=.true.
  type is(min_cov_det);ok=.true.
  end select
 end function
 logical function covariance_fitted(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  class is(empirical_covariance);ok=allocated(model%covariance_)
  type is(min_cov_det);ok=allocated(model%covariance_)
  end select
 end function
 integer function covariance_features(model)result(n)
  class(*),intent(in)::model
  n=0
  select type(model)
  class is(empirical_covariance)
   if(allocated(model%covariance_))n=size(model%covariance_,1)
  type is(min_cov_det);n=model%n_features_in_
  end select
 end function
 subroutine fit_covariance_storage(model,x,sample_weight)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  call require(allocated(x%dense),'covariance fit requires dense input')
  call require(.not.present(sample_weight),'covariance fit does not accept sample_weight')
  select type(model)
  class is(empirical_covariance);call model%fit(x%dense)
  type is(min_cov_det);call model%fit(x%dense)
  class default;call require(.false.,'unsupported covariance estimator')
  end select
 end subroutine
 real(dp)function score_covariance_storage(model,x,sample_weight)result(value)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  call require(allocated(x%dense),'covariance score requires dense input')
  call require(.not.present(sample_weight),'covariance score does not accept sample_weight')
  call require(covariance_fitted(model),'covariance estimator is not fitted')
  select type(model)
  class is(empirical_covariance);value=model%score(x%dense)
  type is(min_cov_det);value=model%score(x%dense)
  class default;call require(.false.,'unsupported covariance estimator')
  end select
 end function
 subroutine copy_base(old,fresh)
  class(empirical_covariance),intent(in)::old
  class(empirical_covariance),intent(inout)::fresh
  fresh%store_precision=old%store_precision;fresh%assume_centered=old%assume_centered
 end subroutine
 subroutine copy_graph(old,fresh)
  class(graphical_lasso),intent(in)::old
  class(graphical_lasso),intent(inout)::fresh
  call copy_base(old,fresh)
  fresh%alpha=old%alpha;fresh%tol=old%tol;fresh%enet_tol=old%enet_tol;fresh%eps=old%eps
  fresh%max_iter=old%max_iter;fresh%mode=old%mode;fresh%covariance=old%covariance
 end subroutine
 subroutine reset_covariance(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  type(empirical_covariance)::e
  type(shrunk_covariance)::s
  type(ledoit_wolf)::l
  type(oas)::o
  type(graphical_lasso)::g
  type(graphical_lasso_cv)::cv
  type(min_cov_det)::m
  handled=.true.
  select type(model)
  type is(empirical_covariance)
   call copy_base(model,e);model=e
  type is(shrunk_covariance)
   call copy_base(model,s);s%shrinkage=model%shrinkage;model=s
  type is(ledoit_wolf)
   call copy_base(model,l);l%block_size=model%block_size;model=l
  type is(oas)
   call copy_base(model,o);model=o
  type is(graphical_lasso)
   call copy_graph(model,g);model=g
  type is(graphical_lasso_cv)
   call copy_graph(model,cv)
   ! The inherited alpha is published by fit, not a GraphicalLassoCV constructor parameter.
   cv%alpha=.01_dp
   cv%n_alphas=model%n_alphas;cv%n_refinements=model%n_refinements;cv%cv=model%cv
   if(allocated(model%alphas))cv%alphas=model%alphas
   if(allocated(model%splits))cv%splits=model%splits
   model=cv
  type is(min_cov_det)
   m%store_precision=model%store_precision;m%assume_centered=model%assume_centered
   m%support_fraction=model%support_fraction;m%random_state=model%random_state;model=m
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_covariance_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  ! Match public constructors; inherited native fields are not automatically parameters.
  select type(model)
  class is(empirical_covariance)
   if(name=='assume_centered')then
    model%assume_centered=value%as_logical();return
   end if
  type is(min_cov_det)
   select case(name)
   case('assume_centered');model%assume_centered=value%as_logical();return
   case('store_precision');model%store_precision=value%as_logical();return
   case('random_state');model%random_state=value%as_integer();return
   case('support_fraction')
    if(value%kind==5)then
     model%support_fraction=0
    else
     model%support_fraction=value%as_real()
     call require(ieee_is_finite(model%support_fraction),'support_fraction must be finite')
     call require(model%support_fraction>0.and.model%support_fraction<=1,'support_fraction must be in (0,1]')
    end if
    return
   end select
  end select
  select type(model)
  type is(empirical_covariance)
   if(name=='store_precision')then
    model%store_precision=value%as_logical();return
   end if
  type is(shrunk_covariance)
   select case(name)
   case('store_precision');model%store_precision=value%as_logical();return
   case('shrinkage');model%shrinkage=value%as_real();return
   end select
  type is(ledoit_wolf)
   select case(name)
   case('store_precision');model%store_precision=value%as_logical();return
   case('block_size');model%block_size=value%as_integer();return
   end select
  type is(oas)
   if(name=='store_precision')then
    model%store_precision=value%as_logical();return
   end if
  type is(graphical_lasso_cv)
   select case(name)
   case('alphas')
    if(allocated(model%alphas))deallocate(model%alphas)
    if(value%kind==2)then
     model%n_alphas=value%as_integer()
    else
     model%alphas=value%as_real_vector()
    end if
    return
   case('n_refinements');model%n_refinements=value%as_integer();return
   case('cv')
    model%cv=5
    if(value%kind/=5)model%cv=value%as_integer()
    if(allocated(model%splits))deallocate(model%splits)
    return
   end select
  type is(graphical_lasso)
   select case(name)
   case('alpha');model%alpha=value%as_real();return
   case('covariance')
    model%covariance='empirical'
    if(value%kind/=5)then
     model%covariance=value%as_text()
     call require(model%covariance=='precomputed','covariance parameter must be None or precomputed')
    end if
    return
   end select
  end select
  select type(model)
  class is(graphical_lasso)
   select case(name)
   case('mode');model%mode=value%as_text();return
   case('tol');model%tol=value%as_real();return
   case('enet_tol');model%enet_tol=value%as_real();return
   case('max_iter');model%max_iter=value%as_integer();return
   case('eps');model%eps=value%as_real();return
   end select
  end select
  handled=.false.
 end subroutine
end module
