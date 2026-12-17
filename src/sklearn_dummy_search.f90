! sklearn 1.6.1 dummy.py, base.py and model_selection/_search.py (BSD-3-Clause).
! Original typed constructor/clone adapters are MIT.
module sklearn_dummy_search
 use sklearn_common,only:dp,require
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_parameter_space,only:parameter_value
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::reset_dummy_fit,set_dummy_parameter
contains
 subroutine reset_dummy_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  type(dummy_classifier)::c
  type(dummy_regressor)::r
  handled=.true.
  select type(model)
  type is(dummy_classifier)
   c%strategy=model%strategy;c%constant=model%constant;c%random_state=model%random_state
   c%constant_is_none=model%constant_is_none
   if(allocated(model%constant_values))c%constant_values=model%constant_values
   model=c
  type is(dummy_regressor)
   r%strategy=model%strategy;r%constant=model%constant;r%quantile=model%quantile
   r%constant_is_none=model%constant_is_none;r%quantile_is_none=model%quantile_is_none
   if(allocated(model%constant_values))r%constant_values=model%constant_values
   model=r
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_dummy_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  real(dp),allocatable::constants(:)
  handled=.true.
  select type(model)
  type is(dummy_classifier)
   select case(name)
   case('strategy');model%strategy=value%as_text()
   case('random_state');model%random_state=value%as_integer()
   case('constant')
    if(allocated(model%constant_values))deallocate(model%constant_values)
    model%constant_is_none=value%kind==5
    if(value%kind==6)then
     constants=value%as_real_vector()
     call require(all(ieee_is_finite(constants)),'dummy class constants must be finite')
     call require(all(constants>=real(-huge(1),dp)-1).and.all(constants<=real(huge(1),dp)),'dummy class constants exceed integer range')
     call require(all(constants==anint(constants)),'dummy class constants must be integral')
     model%constant_values=nint(constants)
    else if(value%kind/=5)then
     model%constant=value%as_integer()
    end if
   case default;handled=.false.
   end select
  type is(dummy_regressor)
   select case(name)
   case('strategy');model%strategy=value%as_text()
   case('quantile')
    model%quantile_is_none=value%kind==5
    if(value%kind/=5)model%quantile=value%as_real()
   case('constant')
    if(allocated(model%constant_values))deallocate(model%constant_values)
    model%constant_is_none=value%kind==5
    if(value%kind==6)then
     model%constant_values=value%as_real_vector()
    else if(value%kind/=5)then
     model%constant=value%as_real()
    end if
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
