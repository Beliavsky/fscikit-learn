! sklearn 1.6.1 _theil_sen.py/base.py constructor and clone contracts (BSD-3-Clause).
! Original typed adapters are MIT; see THIRD_PARTY_NOTICES.md.
module sklearn_theil_search
 use sklearn_common,only:require
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::reset_theil_fit,set_theil_parameter
contains
 subroutine reset_theil_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  type(theil_sen_regressor)::fresh
  handled=.true.
  select type(model)
  type is(theil_sen_regressor)
   fresh%fit_intercept=model%fit_intercept;fresh%n_subsamples=model%n_subsamples
   fresh%max_subpopulation=model%max_subpopulation;fresh%max_iter=model%max_iter
   fresh%tol=model%tol;fresh%random_state=model%random_state
   model=fresh
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_theil_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  integer::count
  handled=.true.
  select type(model)
  type is(theil_sen_regressor)
   select case(name)
   case('fit_intercept');model%fit_intercept=value%as_logical()
   case('n_subsamples')
    if(value%kind==5)then
     model%n_subsamples=0
    else
     count=value%as_integer()
     call require(count>0,'TheilSen search n_subsamples must be positive or None')
     model%n_subsamples=count
    endif
   case('max_subpopulation');model%max_subpopulation=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('tol');model%tol=value%as_real()
   case('random_state');model%random_state=value%as_integer()
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
