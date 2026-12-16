! Owned fit_predict estimator contracts; original MIT typed adapters.
module sklearn_clusterer_box
 use sklearn_common,only:dp,require
 implicit none
 private
 public::clusterer_box,clusterer_fit_predict,clusterer_reset
 abstract interface
  function clusterer_fit_predict(model,x)result(labels)
   import dp
   class(*),intent(inout)::model
   real(dp),intent(in)::x(:,:)
   integer,allocatable::labels(:)
  end function
  subroutine clusterer_reset(model)
   class(*),intent(inout)::model
  end subroutine
 end interface
 type::clusterer_box
  class(*),allocatable::estimator
  procedure(clusterer_fit_predict),pointer,nopass::fit_predict_function=>null()
  procedure(clusterer_reset),pointer,nopass::reset_function=>null()
 contains
  procedure::validate=>box_validate
  procedure::fit_predict=>box_fit_predict
  procedure::constructor_copy=>box_constructor_copy
 end type
contains
 subroutine box_validate(self)
  class(clusterer_box),intent(in)::self
  call require(allocated(self%estimator),'global clusterer estimator is unallocated')
  call require(associated(self%fit_predict_function),'global clusterer fit_predict adapter is unassociated')
  call require(associated(self%reset_function),'global clusterer reset adapter is unassociated')
 end subroutine
 recursive function box_constructor_copy(self)result(copy)
  class(clusterer_box),intent(in)::self
  type(clusterer_box)::copy
  call self%validate()
  allocate(copy%estimator,source=self%estimator)
  copy%fit_predict_function=>self%fit_predict_function;copy%reset_function=>self%reset_function
  call copy%reset_function(copy%estimator)
 end function
 recursive function box_fit_predict(self,x)result(labels)
  class(clusterer_box),intent(inout)::self
  real(dp),intent(in)::x(:,:)
  integer,allocatable::labels(:)
  call self%validate();labels=self%fit_predict_function(self%estimator,x)
  call require(size(labels)==size(x,1),'global clusterer labels must match subcluster count')
 end function
end module
