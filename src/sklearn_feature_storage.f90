! Owned dense/CSR feature storage shared by native composition bridges; MIT.
module sklearn_feature_storage
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  implicit none
  private
  public::composition_matrix,composition_validate,move_composition
  ! Owned tagged result: exactly one storage component is allocated.
  type :: composition_matrix
    real(dp),allocatable::dense(:,:)
    type(csr_matrix),allocatable::sparse
    ! Intermediate Source format for SciPy hstack dispatch; union results are CSR.
    integer,private::sparse_format_=1
  contains
    procedure::is_sparse=>composition_is_sparse
    procedure::n_rows=>composition_rows
    procedure::n_cols=>composition_cols
    procedure::to_dense=>composition_dense
    procedure::source_format=>composition_source_format
    procedure::set_source_format=>composition_set_source_format
  end type
contains
  subroutine move_composition(source,target)
    type(composition_matrix),intent(inout)::source
    type(composition_matrix),intent(out)::target
    call composition_validate(source)
    target%sparse_format_=source%sparse_format_
    call move_alloc(source%dense,target%dense);call move_alloc(source%sparse,target%sparse)
  end subroutine
  subroutine composition_validate(self)
    class(composition_matrix),intent(in)::self
    call require(allocated(self%dense).neqv.allocated(self%sparse),'composition result must have exactly one storage type')
    if(allocated(self%sparse))call self%sparse%validate()
  end subroutine
  logical function composition_is_sparse(self)result(value)
    class(composition_matrix),intent(in)::self
    call composition_validate(self);value=allocated(self%sparse)
  end function
  integer function composition_rows(self)result(value)
    class(composition_matrix),intent(in)::self
    call composition_validate(self)
    if(allocated(self%sparse))then
      value=self%sparse%n_rows
    else
      value=size(self%dense,1)
    end if
  end function
  integer function composition_cols(self)result(value)
    class(composition_matrix),intent(in)::self
    call composition_validate(self)
    if(allocated(self%sparse))then
      value=self%sparse%n_cols
    else
      value=size(self%dense,2)
    end if
  end function
  function composition_dense(self)result(value)
    class(composition_matrix),intent(in)::self
    real(dp),allocatable::value(:,:)
    call composition_validate(self)
    if(allocated(self%sparse))then
      value=self%sparse%to_dense()
    else
      value=self%dense
    end if
  end function
  integer function composition_source_format(self)result(value)
    class(composition_matrix),intent(in)::self
    value=self%sparse_format_
  end function
  subroutine composition_set_source_format(self,value)
    class(composition_matrix),intent(inout)::self
    integer,intent(in)::value
    call require(value==1.or.value==2,'invalid composition source sparse format')
    self%sparse_format_=value
  end subroutine
end module
